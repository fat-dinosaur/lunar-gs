"""R328 固定双目、双层台面和固定透射屏，光照切换造成表观运动。"""

import operator

import numpy as np


def _frequencies():
    rng = np.random.Generator(np.random.PCG64(328))
    cycles = rng.uniform(0.051, 0.158, 32)
    angle = rng.uniform(0.0, 2 * np.pi, 32)
    phase = rng.uniform(0.0, 2 * np.pi, 32)
    radial = 2 * np.pi * cycles
    return tuple(v[:, None, None] for v in (
        radial * np.cos(angle), radial * np.sin(angle), phase
    ))


_KX, _KY, _PHASE = _frequencies()


def _screen(x, y):
    """透射屏的连续解析图案，x、y 为屏上世界坐标。"""
    waves = _KX * x + _KY * y + _PHASE
    np.cos(waves, out=waves)
    return 4095.0 * (0.5 + 0.45 * waves.mean(axis=0))


def pair(eye, i, dx=0., dy=0.):
    """返回两个 64×64 float64 块。dx、dy 是第二灯额外平移，向右、下为正。

    i 按 8 列 × 6 行从 0 起。干预直接延拓本块所在平面，不在台阶处换层。
    """
    cx = {"left": -3.625, "right": 3.625}[eye]
    i = operator.index(i)
    if not 0 <= i < 48 or not (np.isfinite(dx) and np.isfinite(dy)):
        raise ValueError("需要 0..47 的块编号和有限的附加平移")
    row, col = divmod(i, 8)
    u = np.arange(64)[None, :] + (col * 64 - 255.5)
    v = np.arange(64)[:, None] + (row * 64 - 191.5)
    z = 0.0 if row < 3 else 200.0
    depth = 1000.0 - z

    def render(light_x, du, dv):
        # 从针孔到台面，再从台面沿入射光的反方向到固定屏。
        x = cx + (u - du) * (depth / 1000.0)
        y = (v - dv) * (depth / 1000.0)
        return _screen(x + depth * light_x, y)

    return render(1.0, 0.0, 0.0), render(0.9994, dx, dy)
