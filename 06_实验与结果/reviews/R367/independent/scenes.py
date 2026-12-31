"""R367 的 12 对解析双目影像。坐标、相位和边界约定见 DESIGN.md。"""

import numpy as np


# 频率的单位为每 256 px 的周数。各例相位用 1/16 周的整数倍指定。
_FREQ = {
    "B": ((4, 3), (-7, 6), (11, -2)),
    "M": ((17, -9), (-33, 16), (53, 7)),
    "H": ((91, 12), (-73, -28), (55, 39)),
    "P": ((16, 5), (32, -9), (-48, 14)),
    "V": ((0, 24), (1, -35), (-2, 11)),
}
# 名称、中心截距、x 和 y 方向线性系数、纹理、相位编号。
_SINGLE = (
    ("broad", 96.25, 0, 0, "B", 1),
    ("fine", 96.25, 0, 0, "H", 1),
    ("repeat", 104.5, 0, 0, "P", 5),
    ("tilt", 98.75, 0.075, 0.23, "M", 3),
    ("reverse", 108.375, -0.09, -0.27, "M", 7),
    ("exposure", 98.75, 0.075, 0.23, "M", 3),
    ("aperture", 102.625, 0, 0.54, "V", 11),
    ("ripple", 100.875, -0.035, 0.07, "M", 13),
    ("response", 111.375, -0.055, 0.35, "M", 9),
)
# 名称、左缘中心行截距、斜率、条带宽度、远近视差、远近两层纹理与相位。
_DOUBLE = (
    ("step", 222, 0, 77, 94.5, 111.5, ("M", 1), ("H", 5)),
    ("oblique", 309.125, -0.625, 36.5, 91.25, 114.75, ("B", 7), ("M", 11)),
    ("thin", 245.75, 0.375, 9.25, 94, 114, ("M", 13), ("P", 3)),
)


def _texture(x, y, kind, phase):
    if kind == "P":
        x = x % 16
    t = phase / 16
    phases = (t, 2 * t + 1 / 8, -t + 3 / 8)
    value = np.zeros_like(x)
    for (p, q), f, w in zip(_FREQ[kind], phases, (0.46, 0.33, 0.21)):
        value += w * np.sin(2 * np.pi * ((p * x + q * y) / 256 + f))
    return 0.5 + 0.4 * value


def _row(name, v, c, b):
    """返回中心列视差和它对 y 的导数，v 已移至图像中心。"""
    if name == "ripple":
        angle = 2 * np.pi * (v / 18 + 1 / 8)
        return c + b * v + 1.5 * np.sin(angle), b + np.pi / 6 * np.cos(angle)
    return c + b * v, b


def scenes():
    """依次产生名称、左图、右图、左视差和左视差梯度 (du,dv)。"""
    y, x = np.indices((64, 512), dtype=np.float64)
    for name, c, a, b, kind, phase in _SINGLE:
        center, dv = _row(name, y - 31.5, c, b)
        truth = center + a * (x - 255.5)
        slopes = np.empty((*x.shape, 2), dtype=np.float64)
        slopes[..., 0] = a
        slopes[..., 1] = dv
        # 右图的列号同样是 0..511。反解后用连续左坐标采样画幅外的材质。
        source = 255.5 + (x - 255.5 + center) / (1 - a)
        left = _texture(x, y, kind, phase)
        right = _texture(source, y, kind, phase)
        if name == "exposure":
            right = 0.78 * right + 0.14
        elif name == "response":
            gain = 0.85 + 0.10 * np.cos(2 * np.pi * (x / 137 + y / 95 + 0.1))
            right = 0.035 + gain * right**1.25
        yield name, left, right, truth, slopes

    for name, s0, k, w, far, near, bg, fg in _DOUBLE:
        s = s0 + k * (y - 31.5)
        front = (x >= s) & (x < s + w)
        front_r = (x + near >= s) & (x + near < s + w)
        left = np.where(front, _texture(x, y, *fg), _texture(x, y, *bg))
        right = np.where(front_r, _texture(x + near, y, *fg), _texture(x + far, y, *bg))
        truth = np.where(front, float(near), float(far))
        slopes = np.zeros((*x.shape, 2), dtype=np.float64)
        slopes[(x == s) | (x == s + w)] = np.nan
        yield name, left, right, truth, slopes


def _check():
    """只核生成器，既不估计视差也不读取任何外部数据。"""
    y, x = np.indices((64, 512), dtype=np.float64)
    box = np.s_[10:54, 160:496]
    assert x[box].size == 14784
    for spec, first, second in zip(_SINGLE + _DOUBLE, scenes(), scenes(), strict=True):
        name, left, right, d, slopes = first
        assert name == second[0] == spec[0]
        assert all(np.array_equal(u, v, equal_nan=True) for u, v in zip(first[1:], second[1:]))
        assert all(u.shape == x.shape for u in (left, right, d))
        assert slopes.shape == (*x.shape, 2) and all(u.dtype == np.float64 for u in first[1:])
        assert all(0 <= u.min() <= u.max() <= 1 for u in (left, right))
        assert np.isfinite(d).all() and d.min() > 0 and 64 <= d[box].min() <= d[box].max() <= 150
        assert 90 <= d[31:33, 255:257].mean() <= 115
        assert (x - d)[box].min() >= 0 and (x - d)[box].max() <= 511
        hidden = np.zeros_like(x, dtype=bool)
        if spec in _SINGLE:
            _, c, a, b, kind, phase = spec
            # 将左图所有点正向投影，再反解至原坐标。
            center = _row(name, y - 31.5, c, b)[0]
            back = (x - d + center - 255.5 * a) / (1 - a)
            assert np.max(np.abs(x - back)) < 1e-12
            assert np.max(np.abs(np.diff(d, axis=1) - slopes[:, :-1, 0])) < 1e-12
            h = 1e-4
            diff = _row(name, y - 31.5 + h, c, b)[0] - _row(name, y - 31.5 - h, c, b)[0]
            assert np.max(np.abs(diff / (2 * h) - slopes[..., 1])) < 1e-8
            if name == "tilt":
                control = left, right, d
            if name == "exposure":
                assert np.array_equal(left, control[0]) and np.array_equal(d, control[2])
                assert np.array_equal(right, 0.78 * control[1] + 0.14)
            if name == "repeat":
                assert all(np.array_equal(u[:, :-16], u[:, 16:]) for u in (left, right))
        else:
            _, s0, k, w, far, near, bg, fg = spec
            s = s0 + k * (y - 31.5)
            boundary = (x == s) | (x == s + w)
            assert np.isnan(slopes[boundary]).all() and (slopes[~boundary] == 0).all()
            offset = x - d + near - s
            hits = (offset >= 0) & (offset < w)
            hidden = (d == far) & hits
            assert np.all(hits[d == near])
            delta = near - far
            assert np.array_equal(hidden, (x >= s - delta) & (x < s - delta + min(w, delta)))
            assert np.all(hidden[box].sum(axis=1) > 0)
            # 以右相机下的边界和独立的背景/前景坐标核对两个方向。
            for image, shift in ((left, 0), (right, 1)):
                mask = (x >= s - shift * near) & (x < s + w - shift * near)
                for use, z, tex in ((mask, near, fg), (~mask, far, bg)):
                    expected = _texture(x[use] + shift * z, y[use], *tex)
                    assert np.array_equal(image[use], expected)
        print(name, d[box].min(), d[box].max(), int(hidden[box].sum()), int(np.isnan(slopes[box][..., 0]).sum()))


if __name__ == "__main__":
    _check()
