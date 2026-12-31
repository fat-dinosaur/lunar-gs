"""R399 人工逐层基准。只依赖 NumPy，不读取样本、不生成像素深度键。

坐标为整数像心，长度为 m。query 给出插入前已发光 P、剩余透射 T、
从插入点向远看的后景 B、整条旧射线亮度 I、末透射 T_end 及旧层数。
rank 是全场名次，含投影在屏外的层。所有光度均以黑底计算。
"""
from fractions import Fraction
import math

import numpy as np


def fixture():
    """8 条射线各试 6 个深度。alpha 是新核中心的有效不透明度。"""
    cam = dict(width=1281, height=385, fx=1024., fy=1024., cx=640., cy=192.,
               baseline_m=.25)
    n = 13580
    # 其余核置于画布右侧很远，计入全场名次，不增加光度。旧 id 原序递减。
    z = 1 << (np.arange(n) % 4)
    xyz = np.column_stack((4*z, np.zeros(n), z)).astype(np.float32)
    quat = np.tile(np.array([1., 0., 0., 0.], np.float32), (n, 1))
    alpha = np.full(n, .5, np.float32)
    gray = np.full(n, .25, np.float32)
    # eye, u, v, Z, alpha, gray。整数中心与二进分数保证手算点没有中心漂移。
    layers = [
        (0, 16, 8, 4, .25, .5),           # 更早的像素，避免错键恰逢首层
        (0, 562, 123, 4, 7/8, 1/8),
        (1, 562, 123, 4, 1/2, 1/2),
        (1, 600, 60, 2, 1., 1/4),         # 完全遮挡仅为算子压力测试
        (1, 600, 60, 4, 1/2, 1/2),
        (0, 865, 306, 2, 1/128, 1/8),     # 人工两层压缩高亮错位
        (0, 865, 306, 4, 123/128, 23/128),
        (1, 293, 358, 4, 3/4, 1/4),       # 存储在前、id 较大、同深应在后
        (1, 293, 358, 4, 1/2, 3/4),
        (1, 293, 358, 8, 1/2, 1/2),
        (1, 1280, 384, 8, 1/2, 1/4),
    ]
    for i, (e, u, v, d, a, c) in enumerate(layers):
        xyz[i] = ((u-640)*d/1024 + e/4, (v-192)*d/1024, d)
        alpha[i], gray[i] = a, c
    scale = (xyz[:, 2, None] * np.array([.5, .375, .125])/1024).astype(np.float32)
    quat[0] = (.5, -.5, .5, .5)
    field = dict(xyz=xyz, scale=scale, quat=quat, alpha=alpha, gray=gray,
                 id=np.arange(n-1, -1, -1, dtype=np.int64),
                 parent=np.full(n, -1, np.int64), born=np.zeros(n, np.int64))
    rays = [
        ("safe", 0, 561, 123), ("negative", 0, 562, 123),
        ("other_eye", 1, 562, 123), ("shadow", 1, 600, 60),
        ("bright", 0, 865, 306), ("tie", 1, 293, 358),
        ("last", 1, 1280, 384), ("empty", 0, 1280, 384),
    ]
    rows = []
    for name, e, u, v in rays:
        mat = (243/256, 4095/4096) if name == "bright" else (.75, .75)
        for d in (.5, 2., 3., 4., 8., 9.):
            rows.append((name, e, u, v, d, *mat))
    queries = {key: np.asarray(col) for key, col in
               zip(("name", "eye", "u", "v", "z", "alpha", "gray"), zip(*rows))}
    return field, cam, queries


def _project(field, cam):
    """投影三根旋转轴。只剔除整椭圆包围盒不接触画布的核。"""
    xyz = np.asarray(field["xyz"], np.float64)
    z = xyz[:, 2]
    q = np.asarray(field["quat"], np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, i, j, k = q.T
    # 主动旋转，行向量为旋转矩阵各行。
    rot = np.stack((1-2*(j*j+k*k), 2*(i*j-w*k), 2*(i*k+w*j),
                    2*(i*j+w*k), 1-2*(i*i+k*k), 2*(j*k-w*i),
                    2*(i*k-w*j), 2*(j*k+w*i), 1-2*(i*i+j*j)), axis=1)
    axes = rot.reshape(-1, 3, 3) * np.asarray(field["scale"])[:, None, :]
    for e in (0, 1):
        x = (xyz[:, 0] - e*cam["baseline_m"]) / z
        y = xyz[:, 1] / z
        u = cam["cx"] + cam["fx"]*x
        v = cam["cy"] + cam["fy"]*y
        du = (axes[:, 0] - x[:, None]*axes[:, 2]) * (cam["fx"]/z[:, None])
        dv = (axes[:, 1] - y[:, None]*axes[:, 2]) * (cam["fy"]/z[:, None])
        a, b, c = (du*du).sum(1)+.30, (du*dv).sum(1), (dv*dv).sum(1)+.30
        ru, rv = 4*np.sqrt(a), 4*np.sqrt(c)
        possible = ((u+ru >= -1) & (u-ru <= cam["width"]) &
                    (v+rv >= -1) & (v-rv <= cam["height"]))
        for t in np.flatnonzero(possible):
            cov = np.array([[a[t], b[t]], [b[t], c[t]]])
            yield (float(z[t]), int(field["id"][t]), e, u[t], v[t], cov,
                   float(field["alpha"][t]), float(field["gray"][t]))


class Oracle:
    """逐层暴力查询。层次直接按 (Z, id) 排序，不将眼、坐标或深度编码。"""

    def __init__(self, field, camera):
        self.width, self.height = camera["width"], camera["height"]
        self.old_z = np.asarray(field["xyz"][:, 2], np.float64)
        self.old_id = np.asarray(field["id"])
        self.layers = sorted(_project(field, camera), key=lambda a: a[:2])

    def query(self, eye, u, v, z, identifier=None):
        """可广播。默认同深旧层先行，显式 id 时返回该旧层发光之前的量。"""
        automatic = identifier is None
        arrays = np.broadcast_arrays(eye, u, v, np.asarray(z, np.float64),
                                     -1 if automatic else identifier)
        shape = arrays[0].shape
        e, x, y, d, who = [np.ravel(a) for a in arrays]
        if any(a.dtype.kind not in "iu" or np.any((a < 0) | (a >= n))
               for a, n in ((e, 2), (x, self.width), (y, self.height))):
            raise ValueError("整数像心或眼号越界")
        if not np.isfinite(d).all() or who.dtype.kind not in "iu":
            raise ValueError("查询深度或身份非法")
        # 直接数全场排在查询之前的旧核，独立于足迹和局部通量。
        def earlier(zz, ii):
            return np.count_nonzero((self.old_z < zz) |
                                    ((self.old_z == zz) & (automatic | (self.old_id < ii))))
        labels = list(zip(d.tolist(), who.tolist()))
        ranks = {key: earlier(*key) for key in set(labels)}
        rank = np.array([ranks[key] for key in labels], dtype=np.int64)
        p, b, image = np.zeros((3, d.size))
        t, tail, end = np.ones((3, d.size))
        count = np.zeros(d.size, np.int64)
        for depth, index, view, mu, mv, cov, alpha, gray in self.layers:
            dx, dy = x-mu, y-mv
            inv = np.linalg.inv(cov)
            q = inv[0, 0]*dx**2 + 2*inv[0, 1]*dx*dy + inv[1, 1]*dy**2
            hit = (e == view) & (q <= 16)
            count += hit
            h = np.where(hit, alpha*np.exp(-.5*q), 0.)
            before = (depth < d) | ((depth == d) & (automatic | (index < who)))
            # 后景从单位透射独立起算，即使前景全遮挡也能恢复 B。
            hp, hb = h*before, h*(~before)
            p += t*hp*gray
            t *= 1-hp
            b += tail*hb*gray
            tail *= 1-hb
            image += end*h*gray
            end *= 1-h
        values = dict(P=p, T=t, B=b, I=image, T_end=end, count=count, rank=rank)
        return {k: a.reshape(shape) for k, a in values.items()}

    def image(self):
        """独立黑底全图。每一可见层直接在全部整数像心上由远至近覆写。"""
        out = np.zeros((2, self.height, self.width))
        y, x = np.ogrid[:self.height, :self.width]
        for _, _, eye, mu, mv, cov, alpha, gray in reversed(self.layers):
            a, b, c = cov[0, 0], cov[0, 1], cov[1, 1]
            dx, dy = x-mu, y-mv
            q = (c*dx*dx + a*dy*dy - 2*b*dx*dy)/(a*c - b*b)
            hit = q <= 16
            h = alpha*np.exp(-.5*q[hit])
            out[eye][hit] = h*gray + (1-h)*out[eye][hit]
        return out

    def direct(self, eye, u, v, z, alpha, gray):
        """标量。把中心不透明度 alpha 的新层直接放入有序链后重画，不用增量式。"""
        seq = [(float(z), math.inf, float(alpha), float(gray))]
        for depth, idx, e, mu, mv, cov, a, c in self.layers:
            if eye != e:
                continue
            r = np.linalg.solve(np.linalg.cholesky(cov), [u-mu, v-mv])
            q = float(r @ r)
            if q <= 16:
                seq.append((depth, idx, a*math.exp(-q/2), c))
        val = 0.
        for _, _, h, color in sorted(seq, reverse=True):
            val = h*color + (1-h)*val
        return val

def selfcheck():
    """返回可封存的合成摘要。含 48 项、独立全图和二进有理手算。"""
    field, cam, q = fixture()
    o = Oracle(field, cam)
    args = [q[k] for k in ("eye", "u", "v", "z")]
    r = o.query(*args)
    for dtype in (np.int32, np.int64):
        narrow = o.query(*(a.astype(dtype) for a in args[:3]), args[3])
        for k in r:
            np.testing.assert_array_equal(r[k], narrow[k])
    direct = np.array([o.direct(*row) for row in zip(*args, q["alpha"], q["gray"])])
    predicted = r["I"] + r["T"] * q["alpha"] * (q["gray"]-r["B"])
    frame = o.image()
    eye, row, col = np.nonzero(frame)
    covered = o.query(eye, col, row, 3.)
    support = frame[eye, row, col]
    errs = {
        "nonzero_image": float(np.max(abs(covered["I"]-support))),
        "nonzero_split": float(np.max(abs(covered["P"]+covered["T"]*covered["B"]-support))),
        "front_back": float(np.max(abs(r["P"] + r["T"]*r["B"] - r["I"]))),
        "direct_insert": float(np.max(abs(predicted-direct))),
        "full_image": float(np.max(abs(frame[q["eye"], q["v"], q["u"]]-r["I"]))),
    }
    for err in errs.values():
        np.testing.assert_allclose(err, 0, atol=2e-14, rtol=0)
    np.testing.assert_array_equal(r["rank"][q["z"] >= 8], 13580)
    np.testing.assert_array_equal(r["rank"][q["z"] == .5], 0)

    def pos(name, z=3.):
        i, = np.flatnonzero((q["name"] == name) & (q["z"] == z))
        return i

    def hand(name, depth, values):
        j = pos(name, depth)
        np.testing.assert_array_equal(
            [r[k][j] for k in ("P", "T", "B", "I", "T_end", "count")],
            values)

    hand("negative", 3, [0., 1., 7/64, 7/64, 1/8, 1])
    hand("other_eye", 3, [0., 1., 1/4, 1/4, 1/2, 1])
    hand("shadow", 3, [1/4, 0., 1/4, 1/4, 0., 2])
    hand("tie", 4, [15/32, 1/8, 1/4, 1/2, 1/16, 3])
    hand("last", 8, [1/8, 1/2, 0., 1/8, 1/2, 1])
    hand("empty", 3, [0., 1., 0., 0., 1., 0])
    # 改色时截在指定旧层处，不能把同深层一并划入前景。
    specific = o.query(1, 293, 358, 4., identifier=field["id"][7])
    np.testing.assert_array_equal([specific[k] for k in ("P", "T", "B")], [3/8, 1/2, 1/4])
    # 全场同深且 id 不小于指定值的是第 0、1、2、4、6、7 层，含屏上其他像素。
    np.testing.assert_equal(int(specific["rank"]), int(r["rank"][pos("tie", 4)])-6)

    # 人工两层只为复现亮核从中段错到末尾的物理影响，不拟合任何照片。
    f = Fraction
    p, t, b, end = f(1, 1024), f(127, 128), f(123*23, 128**2), f(127*5, 128**2)
    a, c = f(243, 256), f(4095, 4096)
    hand("bright", 3, [float(p), float(t), float(b), float(p+t*b), float(end), 2])
    right = p + t*(a*c+(1-a)*b)
    wrong = p + t*b + end*a*c
    np.testing.assert_equal(direct[pos("bright")], float(right))
    np.testing.assert_equal(o.direct(0, 865, 306, 9., a, c), float(wrong))
    np.testing.assert_equal(direct[pos("negative")], 151/256)
    np.testing.assert_equal(direct[pos("other_eye")], 5/8)

    for bad in ((2, 0, 0, 2), (1, 1281, 384, 2), (0, 0, -1, 0), (1, 0, 0, math.nan)):
        with np.testing.assert_raises(ValueError):
            o.query(*bad)

    # 仅显示乘积位宽，不用此结果查询旧核或计算亮度。
    products = {}
    for name in ("safe", "negative", "shadow", "bright", "tie", "last"):
        j = pos(name)
        e, u, v = (int(q[k][j]) for k in ("eye", "u", "v"))
        pixel = (e*cam["height"] + v)*cam["width"] + u
        exact = pixel*(len(field["id"])+1)
        late = int(np.int64(np.multiply(pixel, 13581, dtype=np.int32)))
        np.testing.assert_equal(late, (exact+2**31) % 2**32 - 2**31)
        products[name] = [pixel, exact, late]
    np.testing.assert_equal(products["safe"], [158124, 2147482044, 2147482044])
    np.testing.assert_equal(products["negative"], [158125, 2147495625, -2147471671])
    np.testing.assert_equal(products["bright"], [392851, 5335309431, 1040342135])
    return {"n_old": len(field["id"]), "shape": list(frame.shape),
            "queries": len(direct), "nonzero": int(eye.size), "max_abs": errs, "pixel_product_late64": products,
            "hot_correct": float(right), "hot_as_last": float(wrong),
            "hot_error": float(right-wrong), "max_depth_rank": int(r["rank"].max())}


if __name__ == "__main__":
    import json

    print(json.dumps(selfcheck(), allow_nan=False, indent=2))
