"""R343 独立 CPU 探针。只接已经验合法的左相机场和对应最早根，不读任何文件。

与 R334 理想参考不同，本探针按相机 Z、文件行号排序，采用早停。
不做 tile 裁剪或视场夹取，不能据此要求 GPU 逐位复现。
"""
import math
import numpy as np


_F = 2073.606492738691
_C = np.array([640.2096481323242, 192.082389831543])
_BLOCK = 4096


def _project(xyz, s, q):
    # wxyz 主动转动。用 q v q* 的叉积形式分别转动三个基向量。
    q = q / np.linalg.norm(q, axis=1)[:, None]
    v = q[:, None, 1:]
    basis = np.eye(3)
    rotated = basis + 2 * np.cross(v, np.cross(v, basis) + q[:, None, :1] * basis)
    # rotated 的每一行是一个旋转后单位轴，轴方差单位 m²。
    sigma = rotated.transpose(0, 2, 1) @ (np.square(s)[:, :, None] * rotated)
    ray = xyz[:, :2] / xyz[:, 2:]
    jac = np.empty((len(xyz), 2, 3))
    jac[:, :, :2] = np.eye(2)
    jac[:, :, 2] = -ray
    jac *= (_F / xyz[:, 2])[:, None, None]
    cov = jac @ sigma @ jac.transpose(0, 2, 1) + 0.3 * np.eye(2)
    return _C + _F * ray, np.linalg.cholesky(cov)


def scalar(field, birth_xyz, uv, original_z):
    """逐探针复合。uv 为 (M,2) 局部整数像素。灰度为黑底预乘和。

    返回 alpha、z(m)、sd(m)、gray、far、away 六个 (M,) 数组。
    far 与 away 独立计算，允许重合。sd 衡量合成中心 Z 的离散程度。
    无命中仅 alpha、gray 为零。辅助内存为深度排列、单块和探针统计量。
    """
    uv = np.asarray(uv)
    z0 = np.asarray(original_z, dtype=float)
    xyz, scale, quat, opacity, color = (np.asarray(field[k]) for k in
                                       ("xyz", "scale", "quat", "alpha", "gray"))
    birth = np.asarray(birth_xyz)
    count = len(uv)
    if uv.shape != (count, 2) or not np.issubdtype(uv.dtype, np.integer):
        raise ValueError("uv 必须是局部整数坐标 (M,2)")
    if birth.shape != xyz.shape or z0.shape != (count,):
        raise ValueError("根中心和探针原深度须分别与场行、探针对齐")
    if not np.all(np.isfinite(z0) & (z0 > 0)):
        raise ValueError("探针原深度须为正且有限")
    result = {key: np.zeros(count) for key in ("alpha", "z", "sd", "gray", "far", "away")}
    mass, mean, m2, gray, far, away = result.values()
    t = np.ones(count)
    order = np.argsort(xyz[:, 2], kind="stable")
    for start in range(0, len(order), _BLOCK):
        pixels = np.flatnonzero(t > 0)
        if not len(pixels):
            break
        rows = order[start:start + _BLOCK]
        block = np.asarray(xyz[rows], dtype=float)
        center, chol = _project(block, np.asarray(scale[rows], dtype=float),
                               np.asarray(quat[rows], dtype=float))
        alpha = np.asarray(opacity[rows], dtype=float)
        root = np.asarray(birth[rows], dtype=float)
        if not np.isfinite(root).all() or np.any(root[:, 2] <= 0):
            raise ValueError("根中心须有限且在相机前方")
        initial = np.rint(_C + _F * (root[:, :2] / root[:, 2:]))
        for p in pixels:
            # 解 L e = uv - center，C = L L^T，不显式求逆。
            dx = (uv[p, 0] - center[:, 0]) / chol[:, 0, 0]
            dy = (uv[p, 1] - center[:, 1] - chol[:, 1, 0] * dx) / chol[:, 1, 1]
            a = alpha * np.exp(-0.5 * (dx * dx + dy * dy))
            for j in np.flatnonzero(a >= 1 / 255):
                effective = min(0.99, a[j])
                next_t = t[p] * (1 - effective)
                if next_t < 1e-4:
                    t[p] = 0  # 仅作已停标识，触发项本身也不计入 mass。
                    break
                weight = t[p] * effective
                t[p] = next_t
                gray[p] += weight * color[rows[j]]
                # 带权在线中心矩，避免 E[Z²] - E[Z]² 在近等深时的相消。
                mass[p] += weight
                delta = block[j, 2] - mean[p]
                mean[p] += (weight / mass[p]) * delta
                m2[p] += weight * delta * (block[j, 2] - mean[p])
                if math.dist(initial[j], uv[p]) > 4:
                    far[p] += weight
                if abs(root[j, 2] - z0[p]) > 1:
                    away[p] += weight
    miss = mass == 0
    mean[miss] = np.nan
    for arr in (m2, far, away):
        arr[miss] = np.nan
        np.divide(arr, mass, out=arr, where=~miss)
    np.sqrt(np.maximum(m2, 0), out=m2)
    return result


def _selfcheck():
    """人工反例。直接运行本文件自测，不读图或模型。"""
    pixel = np.array([[640, 192]])

    def xyz(z, offset=0):
        return np.r_[(pixel[0] + [offset, 0] - _C) * z / _F, z]

    def scene(z, a, g):
        n = len(z)
        return dict(xyz=np.array([xyz(h) for h in z]), scale=np.full((n, 3), .003),
                    quat=np.tile([1., 0., 0., 0.], (n, 1)), alpha=np.array(a),
                    gray=np.array(g), id=np.arange(n)[::-1], parent=np.full(n, -1),
                    born=np.zeros(n, dtype=int))

    def expect(out, **kwargs):
        for key, target in kwargs.items():
            np.testing.assert_allclose(out[key], target, atol=2e-12, rtol=2e-12)

    # 文件行倒置。若表面 Z=10，两核各错 2 m，合成却零误差。
    f = scene([12, 8], [2/3, .4], [.1, .8])
    b = np.array([xyz(12, 5), xyz(8)])
    expect(scalar(f, b, pixel, [8]), alpha=.8, gray=.36, z=10, sd=2, far=.5, away=.5)

    # 两个同深异根的行次序会改变灰度和来源分量，中心 Z 与 sd 不变。
    f = scene([9, 9], [.5, .5], [1., 0.])
    b = np.array([xyz(9, 4.49), xyz(11, 4.51)])
    expect(scalar(f, b, pixel, [10]), z=9, sd=0, gray=.5, far=1/3, away=0)
    rev = {key: value[::-1] for key, value in f.items()}
    expect(scalar(rev, b[::-1], pixel, [10]), z=9, sd=0, gray=.25, far=2/3, away=0)

    # 前两核之后透射率为 0.0002，第三核触发早停，连本项一起丢弃。
    f = scene([5, 7, 8, 9], [1., .98, .8, .1], [0., 0., 1., 1.])
    expect(scalar(f, f["xyz"], pixel, [5]), alpha=.9998, gray=0, z=(.99*5+.0098*7)/.9998)

    # 严格不等号和未命中。恰为 1/255 的有效透明度保留。
    f = scene([8, 9], [np.nextafter(1/255, 0.), 1/255], [1., .5])
    out = scalar(f, f["xyz"], np.array([[640, 192], [0, 0]]), [8, 9])
    expect(out, alpha=[1/255, 0], gray=[.5/255, 0], z=[9, np.nan],
           sd=[0, np.nan], far=[0, np.nan], away=[0, np.nan])

    # 光轴上正负 45°，偏移沿两条对角线的方差分别为 9.3 和 1.3。
    for sign in (-1, 1):
        f = scene([10], [.8], [1.])
        f["xyz"][0] = [0, 0, 10]
        f["scale"][0] = np.array([3, 1, 2]) * (10 / _F)
        f["quat"][0] = [math.cos(math.pi/8), 0, 0, sign * math.sin(math.pi/8)]
        d, e = np.array([641, 193]) - _C
        power = -.25 * ((d + sign * e)**2 / 9.3 + (d - sign * e)**2 / 1.3)
        expect(scalar(f, f["xyz"], np.array([[641, 193]]), [10]),
               alpha=.8 * math.exp(power), z=10, sd=0)

    # 近、远两核分处深度排序的两个块，透射率不得跨块重置。
    n = _BLOCK - 1
    f = scene([8] + [9] * n + [12], [.4] + [0.] * n + [2/3], [.8] + [0.] * n + [.1])
    expect(scalar(f, f["xyz"], pixel, [8]), alpha=.8, gray=.36, z=10, sd=2, far=0, away=.5)


if __name__ == "__main__":
    _selfcheck()
    print("R343 人工逐点合成自测通过")
