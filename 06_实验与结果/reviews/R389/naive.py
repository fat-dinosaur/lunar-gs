"""R389 无参考预测的独立 CPU 复核。仅 NumPy，不调用候选和缓存的实现。

render(rig, field) 接受 field.Rig 同名属性及八数组场，返回双眼整幅合成。
check(base, candidate) 从八数组字典或各自的 NPZ 复核，失败抛异常。
直接运行只做内存中的解析夹具，既不读取也不写入样本。
"""
from os import PathLike

import numpy as np


_KEYS = ("xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born")


def _read(source):
    if isinstance(source, (str, PathLike)):
        with np.load(source, allow_pickle=False) as data:
            return _read(data)
    names = list(source.keys())
    if len(names) != len(_KEYS) or set(names) != set(_KEYS):
        raise ValueError("必须恰有八个场字段")
    return {k: np.asarray(source[k]) for k in _KEYS}


def _covariance(f):
    """主动旋转 wxyz。先验单位长度，再归一消除存储舍入。"""
    n = f["id"].size
    for k, tail in zip(_KEYS, ((3,), (3,), (4,), (), (), (), (), ()), strict=True):
        a = f[k]
        if a.shape != (n, *tail):
            raise ValueError("字段维数错误 " + k)
        if k in _KEYS[:5]:
            if a.dtype.kind != "f" or a.itemsize not in (4, 8) or not np.isfinite(a).all():
                raise ValueError("几何或材质必须是有限单精度或双精度 " + k)
        elif a.dtype.kind != "i":
            raise ValueError("身份字段必须是有符号整数 " + k)
    if np.any(f["xyz"][:, 2] <= 0) or np.any(f["scale"] <= 0):
        raise ValueError("深度和三轴标准差须为正")
    for k in ("gray", "alpha"):
        if np.any((f[k] < 0) | (f[k] > 1)):
            raise ValueError("材质越界 " + k)
    if (np.unique(f["id"]).size != n or np.any(f["id"] < 0)
            or np.any(f["parent"] < -1) or np.any(f["parent"] >= f["id"])
            or np.any(f["born"] < 0)):
        raise ValueError("非法身份或谱系")

    quat = np.asarray(f["quat"], dtype=np.float64)
    norm = np.linalg.norm(quat, axis=1)
    if not np.all(np.abs(norm - 1.) <= 2e-6):
        raise ValueError("四元数未归一")
    w, x, y, z = (quat / norm[:, None]).T
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2*(y*y + z*z)
    R[:, 0, 1] = 2*(x*y - w*z)
    R[:, 0, 2] = 2*(x*z + w*y)
    R[:, 1, 0] = 2*(x*y + w*z)
    R[:, 1, 1] = 1 - 2*(x*x + z*z)
    R[:, 1, 2] = 2*(y*z - w*x)
    R[:, 2, 0] = 2*(x*z - w*y)
    R[:, 2, 1] = 2*(y*z + w*x)
    R[:, 2, 2] = 1 - 2*(x*x + y*y)
    A = R * f["scale"][:, None, :]
    C = A @ A.swapaxes(1, 2)
    if not np.isfinite(C).all():
        raise ValueError("非有限三维协方差")
    eig = np.linalg.eigvalsh(C)
    if not np.all(np.isfinite(eig) & (eig > 0)):
        raise ValueError("数值非正定三维协方差")
    return C, float(eig.min()) if n else None


def check(base, candidate, *, born=121, rig=None):
    """核验旧前缀的 dtype 与 C 序字节。传入 rig 同时复核视差，允许零新增。"""
    a, b = _read(base), _read(candidate)
    n, m = a["id"].size, b["id"].size
    if n == 0 or m < n:
        raise ValueError("需非空旧场且不得删核")
    _covariance(a)
    _, mineig = _covariance(b)
    for k in _KEYS:
        if a[k].dtype != b[k].dtype or a[k].tobytes() != b[k][:n].tobytes():
            raise ValueError("旧场前缀变化 " + k)
    if m > n:
        first = int(a["id"].max()) + 1
        if any(int(t) != first + i for i, t in enumerate(b["id"][n:])):
            raise ValueError("新增编号未从旧场最大值之后连续递增")
        if (np.any(b["parent"][n:] != -1) or np.any(b["born"][n:] != born)
                or born <= int(a["born"].max())):
            raise ValueError("新增谱系错误")
        for key, lo, hi in (("alpha", 1.e-5, .95), ("gray", .0002, .9998)):
            values = b[key][n:]
            low, high = np.array([lo, hi], dtype=values.dtype)
            if np.any((values < low) | (values > high)):
                raise ValueError("新增材质越界 " + key)
    # 单精度是训练重编码的 CPU 近似，实际训练仍需独立比对。
    old_outside = {}
    for dt in (np.float64, np.float32):
        log_s = np.log(b["scale"].astype(dt))
        bad = (~np.isfinite(log_s) | (log_s < -11.) | (log_s > -1.5)).any(axis=1)
        old_outside[dt.__name__] = int(bad[:n].sum())
        if bad[n:].any():
            raise ValueError("新增轴界错误 " + dt.__name__)
        if rig is not None:
            d = dt(rig.fx * rig.base) / b["xyz"][n:, 2].astype(dt)
            if not np.all(np.isfinite(d) & (d >= 48.) & (d <= 396.)):
                raise ValueError("新增视差越界 " + dt.__name__)
    return dict(base_count=n, count=m, added=m-n, unchanged_prefix=True,
                min_eigenvalue_m2=mineig, old_axis_outside=old_outside,
                disparity_checked=rig is not None)


def render(rig, field):
    """完整画布，黑背景。可见比例沿用输入行序，未投影入画或零不透明度为 0。"""
    f = _read(field)
    C, _ = _covariance(f)
    W, H = rig.width, rig.height
    if (min(W, H, rig.fx, rig.fy, rig.base) <= 0
            or not np.isfinite([W, H, rig.fx, rig.fy, rig.cx, rig.cy, rig.base]).all()):
        raise ValueError("相机参数错误")
    order = np.lexsort((f["id"], f["xyz"][:, 2])).tolist()
    xyz = np.asarray(f["xyz"], dtype=np.float64)
    n = len(xyz)
    image = np.zeros((2, H, W))
    alpha = np.zeros_like(image)
    moment = np.zeros_like(image)
    visibility = np.zeros((n, 2))
    for eye in range(2):
        trans = np.ones((H, W))
        x, y, depth = xyz.T
        a = (x - eye * rig.base) / depth
        b = y / depth
        u, v = a * rig.fx + rig.cx, b * rig.fy + rig.cy
        J = np.zeros((n, 2, 3))
        J[:, 0, 0] = rig.fx / depth
        J[:, 1, 1] = rig.fy / depth
        J[:, 0, 2] = -a * J[:, 0, 0]
        J[:, 1, 2] = -b * J[:, 1, 1]
        S = J @ C @ J.swapaxes(1, 2) + .30 * np.eye(2)
        if not np.isfinite(S).all() or not np.isfinite([u, v]).all():
            raise ValueError("投影溢出")
        # 将二维二次型配方。q = dx²/Sxx + (dy - beta dx)²/V。
        xx = S[:, 0, 0]
        beta = S[:, 1, 0] / xx
        var = S[:, 1, 1] - beta * S[:, 1, 0]
        if not np.all((xx > 0) & (var > 0)):
            raise ValueError("投影非正定")
        # q<=16 必有 |dx|<=4 sqrt(Sxx) 和 |dy|<=4 sqrt(Syy)。
        # 向外取整后再判 q。只跳过与画布无交的矩形，绝不截停后层。
        rx, ry = 4*np.sqrt(xx), 4*np.sqrt(S[:, 1, 1])
        x0 = np.floor(np.clip(u - rx, 0, W)).astype(int)
        x1 = np.ceil(np.clip(u + rx + 1, 0, W)).astype(int)
        y0 = np.floor(np.clip(v - ry, 0, H)).astype(int)
        y1 = np.ceil(np.clip(v + ry + 1, 0, H)).astype(int)
        for i in order:
            if x0[i] >= x1[i] or y0[i] >= y1[i]:
                continue
            dx = np.arange(x0[i], x1[i])[None, :] - u[i]
            dy = np.arange(y0[i], y1[i])[:, None] - v[i]
            q = dx*dx/xx[i] + (dy - beta[i]*dx)**2/var[i]
            h = np.where(q <= 16., np.exp(-.5*q)*f["alpha"][i], 0.)
            sl = np.s_[y0[i]:y1[i], x0[i]:x1[i]]
            w = trans[sl] * h
            image[eye][sl] += w * f["gray"][i]
            alpha[eye][sl] += w
            moment[eye][sl] += w * depth[i]
            mass = h.sum()
            if mass > 0:
                visibility[i, eye] = w.sum() / mass
            trans[sl] *= 1 - h
    z = np.divide(moment, alpha, out=np.zeros_like(moment), where=alpha > 1.e-6)
    return dict(image=image, alpha=alpha, z=z, visibility=visibility)


def selftest():
    """仅内存夹具。无随机数、读盘、候选模块或第三方旋转库。"""
    from types import SimpleNamespace

    rig = SimpleNamespace(width=15, height=13, fx=4., fy=4., cx=7., cy=6., base=.5)
    f = dict(xyz=np.array([[0., 0., 2.], [0., 0., 2.], [0., 0., 4.]]),
             scale=np.full((3, 3), np.sqrt(.7)/2),
             quat=np.tile([1., 0., 0., 0.], (3, 1)),
             alpha=np.array([.25, .5, 1.]), gray=np.array([.8, .2, .5]),
             id=np.array([9, 4, 10]), parent=np.full(3, -1), born=np.array([0, 2, 121]))
    old = {k: x[:2].copy() for k, x in f.items()}
    appended = {k: x.copy() for k, x in f.items()}
    appended["scale"][2] = .1
    appended["alpha"][2] = .95
    calibrated = SimpleNamespace(fx=400., base=.5)
    checked = check(old, appended, rig=calibrated)
    if (checked["added"] != 1 or checked["old_axis_outside"]["float64"] != 2
            or check(old, old)["added"] != 0):
        raise AssertionError("追加或保原计数")
    close = lambda x, y: np.testing.assert_allclose(x, y, rtol=2e-14, atol=2e-15)
    out = render(rig, f)
    # 同深 4 在 9 前，最后为 10。左主点的权依次为 .5、.125、.375。
    close([out[k][0, 6, 7] for k in ("image", "alpha", "z")], [.3875, 1., 2.75])
    close(out["visibility"][1], [1., 1.])
    near = render(rig, old)
    close(near["image"][1, 6, 6], .2)
    close(near["alpha"][1, 6, 6], .625)
    # 左眼 S=I，半径 4 像素的圆周保留。后层可见性由同一离散圆手算。
    dy, dx = np.mgrid[-6:7, -7:8]
    r2 = dx**2 + dy**2
    g = np.exp(-.5*r2)*(r2 <= 16)
    close(near["visibility"][0, 0], 1 - .5*np.sum(g*g)/np.sum(g))
    close(near["alpha"][0], .5*g + (1 - .5*g)*.25*g)
    # 前层全黑。剩余透射虽小，后方亮度仍需计入。恰全遮挡时则为零。
    covered = {k: x.copy() for k, x in old.items()}
    covered["gray"][:] = [1., 0.]
    for left in (2.**-24, 0.):
        covered["alpha"][:] = [1., 1. - left]
        close(render(rig, covered)["image"][0, 6, 7], left)
    single = {k: x[:1].copy() for k, x in old.items()}
    single["alpha"][:] = 1.e-6
    tiny = render(rig, single)
    close(tiny["alpha"][0, 6, 7], 1.e-6)
    close(tiny["z"], 0.)
    single["alpha"][:] = .8
    single["scale"][0, 1] = np.sqrt(2.7)/2
    single["quat"][0] = [np.cos(np.pi/8), 0., 0., np.sin(np.pi/8)]
    rotated = render(rig, single)
    # 绕 z 主动转 45 度，(1,1) 沿短轴，(1,-1) 沿长轴。
    close(rotated["alpha"][0, 7, 8], .8*np.exp(-1.))
    close(rotated["alpha"][0, 5, 8], .8*np.exp(-1/3))
    single["xyz"][0, 0] = 100.
    absent = render(rig, single)
    for a in absent.values():
        close(a, 0.)
    for key, index, value in (("xyz", (0, 0), -0.), ("scale", (2, 0), 0.),
                              ("scale", (2, 1), .25), ("xyz", (2, 2), 5.),
                              ("alpha", 2, .951), ("gray", 2, .0001),
                              ("quat", (2, 0), .1), ("id", 2, 11),
                              ("parent", 2, 9), ("born", 2, 122)):
        bad = {k: a.copy() for k, a in appended.items()}
        bad[key][index] = value
        try:
            check(old, bad, rig=calibrated)
        except ValueError:
            continue
        raise AssertionError("漏检 " + key)
    return True


if __name__ == "__main__":
    selftest()
    print("R389 朴素渲染与保原核验的内存自测通过")
