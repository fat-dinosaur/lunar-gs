"""R408 指定射线 CPU 近似重放。只接收内存数组，不读文件或参考值。

依据 stereo78.Stereo.cameras、render41.matrix 和 stereo78_read.direct。
采用设备 radius、16×16 分块和单精度近似。CPU 与 CUDA 对矩阵乘加、
指数、临界截断、深度平局可能不同。须核对 error，不能代替设备读出。
"""
import numpy as np


F = np.float32
TILE = 16


def _need(ok, label):
    if not ok:
        raise ValueError(label)


def _screen(scene, k, eye):
    """与原生视图同样的投影矩阵和椭圆，保留齐次分母的微小修正。"""
    x, y, z = np.asarray(scene["xyz"], dtype=F).T
    w, h = k["width"], k["height"]
    base = float(k["base"]) if eye else 0.
    cx, cy = k["right_cx"] if eye else k["cx"], k["cy"]
    tx, ty = w/(2.*k["fx"]), h/(2.*k["fy"])
    _need(np.all(z > .2), "R403 near plane")
    recip = F(1)/(z+F(1.e-7))

    def screen(t, length, c, g, shift):
        # 在 CPU 上近似 z * p02 + x * p00 的一次融合乘加。
        acc = (z.astype(float)*F(2*(c+.5)/length-1)+F(1/t)*g).astype(F)
        return (((acc+F(-shift/t))*recip+F(1))*F(length)-F(1))*F(.5)

    u, v = screen(tx, w, cx, x, base), screen(ty, h, cy, y, 0.)
    # 旋转为主动 wxyz，已经归一；不重新量化、归一或从图表反投。
    r, i, j, l = np.asarray(scene["quat"], dtype=F).T
    s = np.asarray(scene["scale"], dtype=F).T
    a = np.array([1-2*(j*j+l*l), 2*(i*j-r*l), 2*(i*l+r*j)])*s
    b = np.array([2*(i*j+r*l), 1-2*(i*i+l*l), 2*(j*l-r*i)])*s
    c = np.array([2*(i*l-r*j), 2*(j*l+r*i), 1-2*(i*i+j*j)])*s

    def jac(p, t, n):
        lim = F(1.3)*F(t)
        f = F(n)/(2*F(t))
        return f/z, -f*(np.clip(p/z, -lim, lim)*z)/(z*z)

    xx, xz = jac(x-F(base), tx, w)
    yy, yz = jac(y, ty, h)
    du, dv = xx*a+xz*c, yy*b+yz*c
    aa, ab, bb = (du*du).sum(0)+F(.3), (du*dv).sum(0), (dv*dv).sum(0)+F(.3)
    det = aa*bb-ab*ab
    _need(np.all(det > 0) and np.isfinite(det+u+v).all(), "ellipse")
    return u, v, bb/det, -ab/det, aa/det


def _hits(scene, radius, yx, k, eye):
    """只展开与查询相交的 tile 内对。半径限定 tile，不按像素圆盘删层。"""
    u, v, xx, xy, yy = _screen(scene, k, eye)
    r = np.asarray(radius, dtype=F)
    a = np.asarray(scene["alpha"], dtype=F)
    w, h = (k["width"]+15)//16, (k["height"]+15)//16
    bounds = lambda g, n: np.clip((g/TILE).astype(np.int64), 0, n)
    x0, x1 = bounds(u-r, w), bounds(u+r+15, w)
    y0, y1 = bounds(v-r, h), bounds(v+r+15, h)
    nx, ny = x1-x0, y1-y0
    count = nx*ny*(r > 0)
    pt = (yx[:, 0]//TILE)*w + yx[:, 1]//TILE
    px = np.argsort(pt, kind="stable")
    cut = np.bincount(pt, minlength=w*h).cumsum()
    start = np.r_[0, cut[:-1]]
    pix, row, alpha = [np.empty(0, int)], [np.empty(0, int)], [np.empty(0, F)]
    # 分段枚举核的矩形 tile 集合。保持全部可见核，不对候选层数设截断。
    cum = np.cumsum(count)
    for lo in range(0, int(cum[-1]), 400000):
        pos = np.arange(lo, min(lo+400000, int(cum[-1])))
        q = np.searchsorted(cum, pos, side="right")
        offset = pos-cum[q]+count[q]
        tile = (y0[q]+offset//nx[q])*w+x0[q]+offset%nx[q]
        active = cut[tile] > start[tile]
        q, tile = q[active], tile[active]
        if not len(q):
            continue
        n = cut[tile]-start[tile]
        csum = np.cumsum(n)
        for t in range(0, int(csum[-1]), 300000):
            p = np.arange(t, min(t+300000, int(csum[-1])))
            ix = np.searchsorted(csum, p, side="right")
            g = q[ix]
            j = px[cut[tile[ix]]+p-csum[ix]]
            dx, dy = u[g]-yx[j, 1].astype(F), v[g]-yx[j, 0].astype(F)
            power = F(-.5)*(xx[g]*dx*dx+yy[g]*dy*dy)-xy[g]*dx*dy
            op = np.minimum(F(.99), a[g]*np.exp(np.minimum(power, F(0))))
            ok = (power <= 0) & (op >= F(1/255))
            pix.append(j[ok])
            row.append(g[ok])
            alpha.append(op[ok])
    return tuple(np.concatenate(t) for t in (pix, row, alpha))


def _composite(L, perm=None, keep=None):
    """重建前缀透射；触发 T_next < 1e-4 的那一层本身也不计入。"""
    n = len(L["ptr"])-1
    if perm is None:
        perm = np.arange(len(L["row"]))
    if keep is not None:
        perm = perm[keep[perm]]
    p = L["pix"][perm]
    num = np.bincount(p, minlength=n)
    first = num.cumsum()-num
    out = dict(top_id=np.full(n, -1, np.int64), count=np.zeros(n, int))
    for name in ("image", "alpha", "z", "top_weight", "born_weight"):
        out[name] = np.zeros(n, F)
    wt = np.zeros(len(L["row"]), F)
    # 按长度分桶，避免稀疏长射线决定所有射线的内存。每行按单精度前缀连乘。
    length = 1
    while length <= num.max(initial=0):
        idx = np.flatnonzero((num >= length) & (num < 2*length))
        length *= 2
        if not len(idx):
            continue
        span = np.arange(num[idx].max())
        batch = max(1, 250000//len(span))
        for start in range(0, len(idx), batch):
            i = idx[start:start+batch]
            valid = span < num[i, None]
            h = perm[first[i, None]+np.where(valid, span, 0)]
            a = np.where(valid, L["a"][h], F(0))
            t = np.cumprod(F(1)-a, axis=1)
            w = np.where(t >= F(1.e-4), a, F(0))
            w[:, 1:] *= t[:, :-1]
            wt[h[valid]] = w[valid]
            total = lambda f: np.cumsum(w*f, axis=1)[:, -1]
            out["count"][i] = np.count_nonzero(w, axis=1)
            alpha = total(F(1))
            out["alpha"][i] = alpha
            out["image"][i] = total(L["gray"][h])
            out["z"][i] = np.where(alpha > 1.e-6, total(L["z"][h])/np.maximum(alpha, F(1.e-6)), 0)
            out["born_weight"][i] = total(L["born"][h] != 0)
            top = np.arange(len(i)), w.argmax(axis=1)
            out["top_weight"][i] = w[top]
            out["top_id"][i] = L["id"][h[top]]
    return out, wt


def _derivatives(L, full, alpha):
    """不跨越排序、截断、剔除或封顶点的局部导数，与真实训练方向分开。"""
    p, w, a = L["pix"], L["w"].astype(float), L["a"].astype(float)
    # 对中心 logit 的局部增量，当前项乘 1-alpha，后层乘 -a*(1-alpha)/(1-a)。
    gain = np.where(a < F(.99), 1.-alpha[L["row"]].astype(float), 0.)

    def diff(value):
        term = w*value
        tail = np.r_[0., np.cumsum(term)]
        behind = tail[L["ptr"][p+1]]-tail[1:]
        return np.where(w > 0, gain*(term-a/(1-a)*behind), 0.)

    L["dimage"] = diff(L["gray"])
    L["dz"] = (diff(L["z"])-full["z"][p]*diff(1.))/full["alpha"][p]


def trace(scene, radius, yx, cam, *, eye=1, order_z=None, drops=None, native=None):
    """按指定 (行,列) 重放 R403。cam 为 camera.json 的 camera 字典。

    scene 是 final.npz 的字典，radius 为同眼导出的逐核整数半径。
    order_z 为与场行对齐的旧轴深，只控制排序，不改投影、轴深或透明度。
    drops 的各项独立从完整场删除，接受按场行的布尔向量，或以 layers 为
    入参返回逐层布尔向量的函数。native 是可选的同眼 image/alpha/z 整图。
    full、fixed、drop[name] 的无答 Z 按设备写 0，比较前必须先核 alpha。
    born_weight 为 born 非零各层的未归一前缀质量，top_weight 也未归一。
    layers 用 ptr 分隔，pix 索引输入 yx，row 索引场数组，id 是槽位。
    a 是局部裁剪后消光，w 是原始前缀贡献，早停及以后为 0。dimage、dz
    是固定支撑下对该核中心 opacity logit 的偏导，单位分别为灰度、米。
    error 是 CPU 减同眼设备读出，缺失对差值不应作深度误差使用。
    """
    yx = np.asarray(yx)
    radius = np.asarray(radius)
    z = np.asarray(scene["xyz"], dtype=F)[:, 2]
    _need(eye in (0, 1) and z.size and radius.shape == z.shape and
          np.issubdtype(radius.dtype, np.integer) and (radius >= 0).all(), "eye or radius")
    size = cam["height"], cam["width"]
    _need(yx.ndim == 2 and yx.shape[1] == 2 and np.issubdtype(yx.dtype, np.integer)
          and (yx >= 0).all() and (yx < size).all(), "native (row,column)")
    yx = yx.astype(np.int64, copy=False)
    pix, row, a = _hits(scene, radius, yx, cam, eye)
    seq = np.lexsort((row, z[row], pix))
    pix, row, a = pix[seq], row[seq], a[seq]
    ptr = np.r_[0, np.bincount(pix, minlength=len(yx)).cumsum()]
    L = dict(ptr=ptr, pix=pix, row=row, a=a, id=scene["id"][row], born=scene["born"][row],
             z=z[row], gray=scene["gray"][row].astype(F))
    full, L["w"] = _composite(L)
    _derivatives(L, full, np.asarray(scene["alpha"], dtype=F))
    answer = dict(full=full, layers=L, drop={})
    if order_z is not None:
        order_z = np.asarray(order_z)
        _need(order_z.shape == z.shape and np.isfinite(order_z).all(), "order")
        perm = np.lexsort((row, order_z[row], pix))
        answer["fixed"] = _composite(L, perm=perm)[0]
    for name, rule in (drops or {}).items():
        if callable(rule):
            d = np.asarray(rule(L))
            _need(d.shape == row.shape and d.dtype == bool, "drop by hit")
        else:
            d = np.asarray(rule)
            _need(d.shape == z.shape and d.dtype == bool, "drop by row")
            d = d[row]
        answer["drop"][name] = _composite(L, keep=~d)[0]
    if native is not None:
        answer["error"] = {}
        for key in ("image", "alpha", "z"):
            _need(native[key].shape == size, "native eye")
            answer["error"][key] = full[key].astype(float)-native[key][tuple(yx.T)]
    return answer


def _selftest():
    """两层同灰度手算反例、空射线、重复坐标、早停、重现后层与局部导数。"""
    cam = dict(width=33, height=33, fx=100., fy=100., cx=16., cy=16., right_cx=16., base=.1)
    xyz = np.array([[.1, 0., 2.], [.1, 0., 50.]])
    scene = dict(xyz=xyz, alpha=np.array([.9, .5]), scale=np.array([[.015]*3, [.3]*3]),
                 quat=np.array([[1., 0., 0., 0.]]*2), gray=np.array([.5, .5]),
                 born=np.array([0, 1]), id=np.array([5, 8]))
    yx = np.array([[16, 16], [1, 1], [16, 16]])
    radius = np.array([4, 3])

    def run(pair):
        scene["alpha"] = np.asarray(pair)
        return trace(scene, radius, yx, cam, order_z=xyz[::-1, 2],
                     drops={"far": lambda L: L["z"] >= 10, "old": scene["born"] == 0})

    x, y = run([.9, .5]), run([.5, .9])
    for s in (x, y):
        np.testing.assert_array_equal(s["layers"]["ptr"], [0, 2, 2, 4])
        np.testing.assert_allclose(s["full"]["alpha"], [.95, 0., .95])
        np.testing.assert_allclose(s["full"]["image"], [.475, 0., .475])
        np.testing.assert_allclose(s["drop"]["far"]["z"], [2., 0., 2.])
        np.testing.assert_allclose(s["drop"]["old"]["z"], [50., 0., 50.])
    np.testing.assert_allclose(x["fixed"]["z"][0], (.45*2+.5*50)/.95)
    np.testing.assert_allclose(y["full"]["z"][0]-x["full"]["z"][0], 48*.4/.95)
    cut = run([.995, .992])
    np.testing.assert_array_equal(cut["full"]["count"], [1, 0, 1])
    np.testing.assert_allclose(cut["drop"]["old"]["z"][0], 50.)
    a = np.array([.4, .6])
    L = run(a)["layers"]
    t = np.log(a/(1.-a))
    for i in range(2):
        step = .01*np.eye(2)[i]
        m, p = [run(1/(1+np.exp(-t-sign*step)))["full"] for sign in (-1, 1)]
        for key in ("image", "z"):
            fd = float(p[key][0]-m[key][0])/.02
            np.testing.assert_allclose(fd, L["d"+key][i], atol=3.e-4, rtol=0.)
    return [float(q["full"]["z"][0]) for q in (x, y)]


def _brute():
    """仅人工小场。用双精度针孔、显式完整协方差、逐层循环另算两眼。"""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(408)
    k = dict(width=69, height=67, fx=87.2, fy=99., cx=32.15, cy=33., base=.106, right_cx=35.6)
    n = 1000
    u, v = rng.uniform(11., 57., (2, n))
    z = np.round(rng.uniform(1., 5., n), 2)
    xyz = np.column_stack([(u-k["cx"])*z/k["fx"], (v-k["cy"])*z/k["fy"], z])
    scale = z[:, None]*rng.uniform(.3, 1.6, (n, 3))/k["fx"]
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    born = rng.integers(0, 2, n)
    scene = dict(xyz=xyz, gray=rng.random(n), alpha=rng.uniform(.45, .95, n), id=np.arange(n),
                 quat=q, scale=scale, born=born)
    rad = rng.integers(2, 10, n)
    yx = rng.integers(1, 66, (96, 2))
    maxerr = np.zeros(3)
    for eye in (0, 1):
        t = trace(scene, rad, yx, k, eye=eye, order_z=-z, drops={"old": born == 0})
        L = t["layers"]
        local = xyz.copy()
        local[:, 0] -= eye*k["base"]
        uv = local[:, :2]/z[:, None]*[k["fx"], k["fy"]]+[k["right_cx"] if eye else k["cx"], k["cy"]]
        J = np.zeros((n, 2, 3))
        J[:, 0, 0], J[:, 1, 1] = k["fx"]/z, k["fy"]/z
        J[:, :, 2] = -local[:, :2]/z[:, None]**2*[k["fx"], k["fy"]]
        A = J@(Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()*scale[:, None, :])
        B = np.linalg.inv(A@A.transpose(0, 2, 1)+.3*np.eye(2))
        low = np.trunc((uv-rad[:, None])/16)
        high = np.trunc((uv+rad[:, None]+15)/16)
        for i, xy in enumerate(yx[:, ::-1]):
            live = ((low <= xy//16) & (xy//16 < high)).all(1)
            delta = uv-xy
            power = -.5*np.einsum("ni,nij,nj->n", delta, B, delta)
            op = np.minimum(.99, scene["alpha"]*np.exp(power))
            rows = np.flatnonzero(live & (op >= 1/255))
            rows = rows[np.argsort(z[rows], kind="stable")]
            np.testing.assert_array_equal(rows, L["row"][L["ptr"][i]:L["ptr"][i+1]])
            for sel, f in [(rows, t["full"]), (rows[np.argsort(-z[rows], kind="stable")], t["fixed"]),
                           (rows[born[rows] > 0], t["drop"]["old"])]:
                tr, image, alpha, az = 1., 0., 0., 0.
                for r in sel:
                    if tr*(1-op[r]) < 1.e-4:
                        break
                    w = tr*op[r]
                    tr *= 1-op[r]
                    image += w*scene["gray"][r]
                    alpha += w
                    az += w*z[r]
                read = np.array([f[a][i] for a in ("image", "alpha", "z")])
                err = np.abs(np.array([image, alpha, az/alpha if alpha else 0.])-read)
                maxerr = np.maximum(err, maxerr)
    _need(maxerr.max() < 1.e-4, "synthetic brute force")
    return maxerr.tolist()


if __name__ == "__main__":
    print(dict(same_image_z_m=_selftest(), max_abs_image_alpha_z=_brute()))
