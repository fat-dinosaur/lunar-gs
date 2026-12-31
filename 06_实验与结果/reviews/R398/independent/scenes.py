"""R398 独立校正双目人工场。算法只可读取左右图、旧视差及相机标量。"""

import numpy as np


_H, _W = 64, 144
_F, _B = 128.0, 0.075
_ISOLATED = (
    (7, 8), (14, 9), (24, 7), (36, 8),
    (44, 18), (38, 44), (30, 58), (10, 56),
)


def _hole(u, v):
    return (48 <= u) & (u < 96) & (12 <= v) & (v < 52)


def _core(u, v):
    return (60 <= u) & (u < 84) & (22 <= v) & (v < 42)


def _strips(u, v):
    """返回前层区域编号，零表示没有前层。"""
    band = (16 <= v) & (v < 48)
    return np.select(
        [band & (54 <= u) & (u < 57),
         band & (66 <= u) & (u < 71),
         band & (81 <= u) & (u < 92)],
        [3, 4, 5], default=0,
    )


def _g(u, v):
    return (0.50 + 0.19 * np.sin(0.37 * u + 0.13 * v)
            + 0.15 * np.cos(0.81 * u - 0.35 * v)
            + 0.10 * np.sin(0.16 * u - 0.63 * v)
            + 0.05 * np.cos(1.19 * u + 0.74 * v))


def _h(u, v):
    return _g(1.12 * u + 14, 0.90 * v + 7)


def _periodic(u, v):
    s = u % 6
    return (0.50 + 0.23 * np.sin(np.pi * s / 3 + 0.19 * v)
            + 0.12 * np.cos(2 * np.pi * s / 3 - 0.31 * v)
            + 0.08 * np.cos(0.61 * v))


def _weave(u, v):
    return np.where(_hole(u, v), _periodic(u, v), _g(u, v))


def _support(u, v):
    rng = np.random.Generator(np.random.PCG64(398))
    offsets = rng.integers(0, 3, size=(_H, 43), dtype=np.int64)
    mask = np.zeros((_H, _W), dtype=bool)
    mask[np.arange(_H)[:, None], 3 * np.arange(5, 48) + offsets] = True
    return mask & ~_hole(u, v)


def make():
    """按预登记顺序生成各场。返回数组彼此独立，轴深和基线单位为米。"""
    v, u = np.indices((_H, _W), dtype=np.int64)
    support = _support(u, v)
    regions = np.where(_core(u, v), 2, np.where(_hole(u, v), 1, 0))
    scenes = {}

    def add(name, left, right, d, *, blocked=False, tag=regions, shifts=0.0):
        # 右眼横坐标不舍入。已知投影单调或位于同一层时无需额外排序。
        ur = u - d
        visible = (0 <= ur) & (ur <= _W - 1) & ~np.asarray(blocked, dtype=bool)
        scenes[name] = {
            "left": np.array(left, dtype=np.float64, copy=True),
            "right": np.array(right, dtype=np.float64, copy=True),
            "old": np.where(support, d + shifts, np.nan),
            "d": np.array(d, dtype=np.float64, copy=True),
            "visible": visible,
            "tag": np.array(tag, dtype=np.int16, copy=True),
            "f": _F, "B": _B, "cx": (_W - 1) / 2, "cy": (_H - 1) / 2,
        }

    def layers(name, front, back_color, front_color, tag):
        # u 分别在左右像面上遍历。右眼透过前层外的空隙看见完整延展的背景。
        left_near = front(u, v)
        right_near = front(u + 13, v)
        left = np.where(left_near, front_color(u, v), back_color(u, v))
        right = np.where(right_near, front_color(u + 13, v), back_color(u + 7, v))
        d = np.where(left_near, 13.0, 7.0)
        # 左背景点在右眼横坐标 u−7。沿同一右眼射线查询前层左坐标 u+6。
        blocked = ~left_near & front(u + 6, v)
        add(name, left, right, d, blocked=blocked, tag=tag)

    # 斜面由同一条连续纹理解析采样，避免对左图二次插值。
    slope = 10.0 + (u - v - 40) / 32.0
    left = _g(u, v)
    right = _g((32 * (u + 10) - v - 40) / 31.0, v)
    add("tilt", left, right, slope)
    j = u // 3
    shifts = np.zeros_like(slope)
    shifts[(8 <= j) & (j <= 11) & (24 <= v) & (v <= 35)] = 4.0
    for group, row in _ISOLATED:
        shifts[(j == group) & (v == row)] = -4.0
    add("tilt_shift", left, right, slope, shifts=shifts)

    labels = _strips(u, v)
    layers("fins", lambda x, y: _strips(x, y) != 0,
           _g, _h, np.where(labels != 0, labels, regions))

    uniform = np.full_like(slope, 0.5)
    flat = np.full_like(slope, 7.0)
    add("matte", uniform, uniform, flat)
    a = np.clip(np.minimum(u - 48, 96 - u) / 12.0, 0.0, 1.0)
    b = np.clip(np.minimum(v - 12, 52 - v) / 10.0, 0.0, 1.0)
    add("matte_rise", uniform, uniform, 7.0 + 6.0 * a * b)

    add("weave", _weave(u, v), _weave(u + 7, v), flat)
    layers("weave_lip", _core, _weave, _periodic, regions)
    return scenes
