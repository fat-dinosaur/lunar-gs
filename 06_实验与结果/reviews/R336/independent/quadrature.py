"""R336 单条射线的独立数值基准。直接积分峰值为 1 的原密度，返回米。

人工自检预设。非对称旋转、三条不等轴、非单位斜射线，近截面落在
1.2σ 椭球内。分别积分至无穷和至出射点，要求与世界坐标复合 Simpson
复算的差小于 1e-10 m。同时核对截面、方向尺度、旋转、相切和米制缩放。

精度依据（精确算术）。在标准化弧长 u 的任一实数中点附近，复变量偏移
z 满足 |z|<=2 时，原密度的解析延拓模长至多 exp((Im z)^2/2)<=exp(2)。
段内 |z|<=1/2，故 Cauchy 估计给出 31 次 Taylor 余项上界
E = exp(2) * (1/4)^32 / (1 - 1/4)。16 点 Gauss-Legendre 对 31 次多项式
精确且权重为正，所有段总长至多 24，故求积误差至多 48 E / speed 米。
另有下方的截尾界。两项均不包括浮点舍入和交点定位误差。
"""
from __future__ import annotations

import math

import numpy as np


_X, _W = np.polynomial.legendre.leggauss(16)


def _array(value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"需要形状 {shape} 的有限实数数组")
    return a


def integral(origin, direction, center, R, axes, near, k=None) -> float:
    """从世界弧长 near 积至无穷。R 的列为局部轴的世界方向，axes 为 σ。

    k 给出时只计局部标准化半径 <= k 的部分，不对密度重新归一化。
    不含消光系数。仅供常规尺度的双精度对照，极端长距离、细轴或
    贴近相切时，交点可能对浮点输入敏感。
    """
    o, d, c, a = (_array(x, (3,)) for x in (origin, direction, center, axes))
    rot = _array(R, (3, 3))
    near = float(near)
    if not math.isfinite(near) or np.any(a <= 0):
        raise ValueError("近截距离须有限，半轴须全为正")
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-10, rtol=0) or np.linalg.det(rot) <= 0:
        raise ValueError("R 须为局部到世界的正交旋转")
    if k is not None:
        k = float(k)
        if not math.isfinite(k) or k < 0:
            raise ValueError("截断半径须有限且非负")
    if not np.any(d):
        raise ValueError("方向须非零")
    d = d / np.max(np.abs(d))
    d /= math.hypot(*d)

    # u 是从标准化局部直线上离原点最近处起算的有向长度。
    # 此处只用直线几何选区间和步长，求积节点仍逐个计算三维局部原密度。
    q = rot.T @ (o - c) / a
    v = rot.T @ d / a
    speed = math.hypot(*v)
    n = v / speed
    u0 = math.fsum(q * n)
    foot = q - u0 * n
    limit = 12.0
    if k is not None:
        radius = math.hypot(*foot)
        if radius >= k:
            return 0.0
        limit = min(limit, math.sqrt((k - radius) * (k + radius)))
    left = max(-limit, u0 + near * speed)
    if left >= limit:
        return 0.0

    # |u| > 12 的两尾至多 2 exp(-72)/(12 speed) 米，此界来自
    # u>=12 时 1<=u/12。每段宽度至多 1，最后乘世界弧长微元 du/speed。
    count = math.ceil(limit - left)
    half = (limit - left) / (2 * count)
    mid = left + (2 * np.arange(count) + 1) * half
    points = mid[:, None] + half * _X
    local = foot + points[:, :, None] * n
    density = np.exp(-0.5 * np.sum(local * local, axis=2))
    return float(np.sum(density @ _W) * half / speed)


def _simpson_fixture(o, d, c, rot, axes, near, k, count):
    """只对本例使用。直接从世界点求密度，近端已在球内时二分求远端。"""
    unit = d / np.linalg.norm(d)

    def r2(s):
        delta = o + np.asarray(s)[..., None] * unit - c
        return np.sum(np.square((delta @ rot) / axes), axis=-1)

    far = np.linalg.norm(c - o) + 12 * max(axes)
    if k is not None:
        assert r2(near) < k * k < r2(far)
        low = near
        for _ in range(64):
            mid = (low + far) / 2
            if r2(mid) < k * k:
                low = mid
            else:
                far = mid
    f = np.exp(-0.5 * r2(np.linspace(near, far, count + 1)))
    total = f[0] + f[-1] + 4 * f[1::2].sum() + 2 * f[2:-1:2].sum()
    return float(total * (far - near) / (3 * count))


def self_test():
    o = np.array([-2.1, 0.6, 0.9])
    d = np.array([7.0, -1.0, 3.0])
    c = np.array([0.25, 0.45, 1.85])
    rot = np.array([[-10, 2, 11], [10, -5, 10], [5, 14, 2]]) / 15
    axes = np.array([0.35, 0.90, 1.80])
    near = 2.1
    for k in (None, 1.2):
        args = (o, d, c, rot, axes, near, k)
        value = integral(*args)
        coarse = _simpson_fixture(*args, 4096)
        fine = _simpson_fixture(*args, 8192)
        print(f"k={k}  integral={value:.16g} m  Simpson={fine:.16g} m  "
              f"diff={abs(value-fine):.3g}  refinement={abs(fine-coarse):.3g}")
        assert max(abs(value - fine), abs(fine - coarse)) < 1e-10
        assert abs(value - integral(o, d, c, rot.T, axes, near, k)) > 1e-3
        assert abs(value - integral(o, 13*d, c, rot, axes, near, k)) < 1e-13
        assert abs(3*value - integral(3*o, d, 3*c, rot, 3*axes, 3*near, k)) < 1e-13
        local = (o + near * d / np.linalg.norm(d) - c) @ rot / axes
        h = 1e-5
        diff = (integral(*args[:5], near+h, k) - integral(*args[:5], near-h, k)) / (2*h)
        assert abs(diff + np.exp(-0.5 * (local @ local))) < 1e-9

    def sphere(y, near):
        return integral([-2, y, 0], [1, 0, 0], [0, 0, 0], np.eye(3), [1]*3, near, 1)

    assert sphere(1, 0) == sphere(1.1, 0) == sphere(0, 3) == 0.0
    assert sphere(0.999, 0) > 0.0
    assert abs(sphere(0, 0) - 2 * sphere(0, 2)) < 1e-14


if __name__ == "__main__":
    self_test()
