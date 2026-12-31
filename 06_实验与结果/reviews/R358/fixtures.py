"""R358 人工双目。像素中心为整数，视差 d = uL - uR，单位 px。"""

import numpy as np


def _texture(x, y):
    """连续平面纹理。沿两个独立方向各叠加一对频率比为无理数的波。"""
    p, q = x + 0.5 * y, x - 0.75 * y
    t = 2.0 * np.pi
    waves = (
        np.sin(t * p / 11.0)
        + np.cos(t * np.sqrt(2.0) * p / 9.0)
        + np.cos(t * q / 15.0)
        + np.sin(t * np.sqrt(3.0) * q / 10.0)
        + np.sin(t * (0.08 * x - 0.15 * y))
        + np.cos(t * (0.13 * x + 0.03 * y))
        + np.sin(t * (0.05 * x + 0.12 * y))
        + np.cos(t * (0.16 * x - 0.04 * y))
    )
    return 0.5 + waves / 16.0


def pair(du, dv):
    """返回左右亮度和左图几何视差，均为 96×512 的 float64 数组。

    真值覆盖整个左图，包括对应点超出右图范围的部分。
    """
    du, dv = float(du), float(dv)
    if not (np.isfinite(du) and np.isfinite(dv) and du < 1.0):
        raise ValueError("斜率须有限且横向投影须保序")
    v, u = np.indices((96, 512), dtype=np.float64)
    x, y = u - 255.5, v - 47.5
    left = _texture(x, y)
    # 右眼光线与无限平面相交，解 xR = (1-du) xL - 100.25 - dv y。
    right = _texture((x + 100.25 + dv * y) / (1.0 - du), y)
    truth = 100.25 + du * x + dv * y
    return left, right, truth
