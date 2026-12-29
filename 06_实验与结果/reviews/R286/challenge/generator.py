"""R286 三维薄片模拟。仅用于生成与评分，参数和真值不交给预测器。"""

from dataclasses import dataclass
from operator import index

import numpy as np


_H, _W = 56, 104
_CX, _CY = 51.5, 27.5
_OPTICS = ((112., .124), (84., .179), (118., .165), (92., .112))


@dataclass(frozen=True)
class _Sheet:
    p: float
    a: float
    c: float
    k: float = 0.
    outline: str = "all"
    material: int = 0


# 数值系数的米制三维方程见 design.md。每景第一面覆盖整个视野。
_SCENES = (
    (_Sheet(4.55, .027, -.017), _Sheet(5.25, -.047, .022), _Sheet(4.55, .003, .058)),
    (_Sheet(6.70, .045, .038, -.0007),),
    (_Sheet(4.38, .019, -.008), _Sheet(9.93, .043, .012, 0., "washer", 1)),
    (_Sheet(3.85, -.012, .006), _Sheet(11.48, .008, -.015, 0., "screen", 1)),
    (_Sheet(4.35, -.004, -.014, .0008), _Sheet(7.91, .033, .012, 0., "angle", 1),
     _Sheet(11.84, -.034, .007, 0., "arc", 2)),
    (_Sheet(4.65, .013, .028), _Sheet(8.45, -.077, .018, 0., "lozenge", 1),
     _Sheet(8.02, .085, -.024, 0., "leaf", 2)),
    (_Sheet(5.3, .032, -.029, .0005), _Sheet(8.43, .004, .016, 0., "fins", 1)),
    (_Sheet(3.85, .009, .011), _Sheet(6.32, -.017, -.012, 0., "wing", 1),
     _Sheet(10.8, .044, -.023, 0., "rim", 2), _Sheet(12.25, -.006, .005, 0., "spar", 3)),
)


def _inside(shape, x, y):
    if shape == "all":
        return True
    if shape == "washer":
        r = ((x + .25*y) / 25)**2 + ((y + 1) / 19)**2
        return (r >= .29) & (r <= 1)
    if shape == "screen":
        s = x + .17*y
        return (abs(s) <= 29) & (abs(y) <= 27) & (abs((s + 7) % 14 - 7) >= 3)
    if shape == "angle":
        return (abs(x + 8 - .43*abs(y + 1)) <= 18) & (abs(y) <= 23)
    if shape == "arc":
        return abs(x - .59*y + .016*y*y - 8) <= 4.25
    if shape == "lozenge":
        return ((x + 8 - .31*y) / 20)**2 + ((y + 2) / 21)**2 <= 1
    if shape == "leaf":
        return ((x - 8 + .4*y) / 20)**2 + ((y - 4) / 17)**2 <= 1
    if shape == "fins":
        s = x - .32*y
        return (abs(s) < 32) & (abs((s + 6) % 12 - 6) <= 1.55 + .046*y)
    if shape == "wing":
        return ((x + 7 + .18*y) / 24)**2 + ((y - 1) / 21)**2 <= 1
    if shape == "rim":
        r = ((x - 7) / 18)**2 + ((y + 1) / 15)**2
        return (r >= .55) & (r <= 1)
    if shape == "spar":
        return (abs(x + .62*y + 2) <= 2.3) & (abs(y) <= 21)
    raise ValueError(shape)


# (中心亮度, 振幅上限, 格点密度 /m, 重复波占比)
_PAINT = (
    ((.49, .39, 6.9, 0.),),
    ((.51, .35, 4.6, .74),),
    ((.31, .25, 4.1, 0.), (.69, .26, 11.2, 0.)),
    ((.48, .33, 5.8, .81), (.50, .28, 16.5, .08)),
    ((.52, .069, 6.7, 0.), (.43, .25, 8.2, .17), (.67, .29, 17., 0.)),
    ((.48, .34, 7.8, .17), (.53, .36, 9., .47), (.33, .27, 14., 0.)),
    ((.44, .37, 7.2, .12), (.60, .22, 9.3, .32)),
    ((.47, .28, 9., .09), (.48, .17, 12., 0.), (.51, .27, 18., .24),
     (.49, .35, 17., 0.)),
)


def _palette(i):
    for m, paint in enumerate(_PAINT[i]):
        rng = np.random.Generator(np.random.PCG64([286, i, 0, m]))
        yield paint, rng.uniform(-1., 1., size=(3, 128, 128))


def _lattice(field, u, v):
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    a, b = a*a*(3 - 2*a), b*b*(3 - 2*b)
    i1, j1 = (i + 1) % 128, (j + 1) % 128
    i, j = i % 128, j % 128
    top = (1 - a)*field[j, i] + a*field[j, i1]
    bottom = (1 - a)*field[j1, i] + a*field[j1, i1]
    return (1 - b)*top + b*bottom


def _light(palette, x, y, z):
    (mean, amp, rate, fraction), fields = palette
    u = rate*(x + .21*y + .11*z)
    v = rate*(y - .16*x + .07*z)
    rough = (.51*_lattice(fields[0], u, v) + .32*_lattice(fields[1], 2*u, 2*v)
             + .17*_lattice(fields[2], 4*u, 4*v))
    wave = 4*abs((rate*(x + .07*y) % 1) - .5) - 1
    return mean + amp*((1 - fraction)*rough + fraction*wave)


def _trace(i, s, r, y, palette=None):
    """r、y 为相对主点的像坐标，s=0,1,-1 分别对应中心、左、右。"""
    f, b = _OPTICS[i % 4]
    best = np.zeros_like(r)
    material = np.empty(r.shape, dtype=np.int8)
    for sheet in _SCENES[i]:
        d = (sheet.p + sheet.a*r + sheet.c*y + sheet.k*y*y) / (1 + s*sheet.a)
        take = (d > best) & _inside(sheet.outline, r - s*d, y)
        best[take] = d[take]
        material[take] = sheet.material
    if not (best > 0).all():
        raise ValueError("视野内光线未击中表面")
    if palette is None:
        return best
    light = np.empty_like(best)
    for m, paint in enumerate(palette):
        at = material == m
        z = f*b / best[at]
        light[at] = _light(paint, r[at]*z/f - s*b, y[at]*z/f, z)
    return light


def _edge(d):
    jump = np.zeros(d.shape, dtype=bool)
    for axis in (0, 1):
        mask = np.abs(np.diff(d, axis=axis)) >= 1.
        line = np.moveaxis(jump, axis, 0)
        line[:-1] |= np.moveaxis(mask, axis, 0)
        line[1:] |= np.moveaxis(mask, axis, 0)
    patch = np.lib.stride_tricks.sliding_window_view(np.pad(jump, 1), (3, 3))
    return patch.any(axis=(-1, -2))


def render(i):
    """返回三张同曝光灰度图、纯数值相机字典、仅供评分的中心射线真值。"""
    i = index(i)
    if not 0 <= i < 8:
        raise ValueError("景号须在 0 至 7 内")
    f, b = _OPTICS[i % 4]
    camera = dict(f=f, b=b, cx=_CX, cy=_CY)
    v, u = np.indices((_H, _W), dtype=np.float64)
    d = _trace(i, 0, u - _CX, v - _CY)
    visible = []
    for s in (1, -1):
        side = u + s*d
        hit = _trace(i, s, side - _CX, v - _CY)
        visible.append((side >= 0) & (side <= _W - 1) & (abs(f*b/hit - f*b/d) <= 1e-8))
    truth = dict(disparity=d, visible=np.stack(visible), edge=_edge(d))

    palette = tuple(_palette(i))
    images = np.empty((3, _H, _W), dtype=np.float64)
    v, u = np.indices((4*_H, 4*_W), dtype=np.float64)
    r, y = (u + .5)/4 - .5 - _CX, (v + .5)/4 - .5 - _CY
    for j, s in enumerate((0, 1, -1)):
        pixel = _trace(i, s, r, y, palette).reshape(_H, 4, _W, 4).mean(axis=(1, 3))
        rng = np.random.Generator(np.random.PCG64([286, i, 1, j]))
        images[j] = pixel + rng.uniform(-.002, .002, (_H, _W))
    return images, camera, truth
