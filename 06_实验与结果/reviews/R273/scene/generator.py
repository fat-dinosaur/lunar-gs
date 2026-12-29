"""R273 人工场景。米制三维求交，仅供生成和评分。"""

from dataclasses import dataclass
from math import cos, sin
from operator import index as integer_index

import numpy as np


H, W = 56, 104
F, B = 96.0, 0.15
CX, CY = 51.5, 27.5
CAMERAS = (0.0, -B, B)


@dataclass(frozen=True)
class Back:
    # Z + qx X² + qy Y² = z0 + ax X + ay Y
    z0: float
    ax: float = 0.0
    ay: float = 0.0
    qx: float = 0.0
    qy: float = 0.0


@dataclass(frozen=True)
class Box:
    center: tuple
    half: tuple
    roll: float  # 绕 Z 轴旋转，弧度


@dataclass(frozen=True)
class Ball:
    center: tuple
    radius: float


# 每项为（实体，灰度均值，纹理强度，相位）。相位为空时用周期材质。
_WORLDS = (
    ((Back(2.968, .37, -.25), .49, .40, .9),),
    ((Back(3.83, -.04, .09, .41, .19), .54, .30, 2.7),),
    (
        (Back(4.19, .19, .12), .46, .29, 3.1),
        (Box((-.316, .026, 1.53), (.17, .292, .067), -.16), .70, .23, .5),
        (Ball((.38, -.08, 2.08), .282), .28, .22, 5.8),
    ),
    (
        (Back(4.66), .48, .32, None),
        (Box((-.305, -.02, 1.70), (.092, .448, .066), .23), .52, .25, 2.4),
        (Box((.297, .03, 1.913), (.141, .477, .035), -.29), .47, .26, .1),
    ),
    (
        (Back(4.26, -.058, .035), .60, .31, 4.6),
        (Box((.012, -.013, 2.32), (.55, .388, .065), .06), .43, .30, 1.7),
        *((Box((x, .01, 1.17), (.014, .38, .018), .037),
           .29 + .055 * j, .23, .87 * j)
          for j, x in enumerate((-.443, -.232, -.09, .048, .199, .416))),
    ),
    (
        (Back(4.53, .02, -.06, .13, .20), .47, .34, 5.2),
        (Ball((-.349, .104, 2.42), .406), .51, .08, 3.3),
        (Ball((.407, -.15, 2.86), .457), .45, .29, 1.1),
        (Box((.025, .011, 1.456), (.562, .061, .029), -.41), .49, .14, 4.1),
    ),
)


def _depth(obj, origin, dx, dy):
    """相机 (origin,0,0)，射线方向 (dx,dy,1)，返回首交的轴向深度。"""
    if isinstance(obj, Back):
        a = obj.qx * dx**2 + obj.qy * dy**2
        b = 1 + (2 * obj.qx * origin - obj.ax) * dx - obj.ay * dy
        c = obj.qx * origin**2 - obj.ax * origin - obj.z0
        # 六景都有 b>0, c<0。此写法也包含平面 a=0。
        return -2 * c / (b + np.sqrt(b**2 - 4 * a * c))

    x, y, z = obj.center
    if isinstance(obj, Ball):
        a = 1 + dx**2 + dy**2
        b = (x - origin) * dx + y * dy + z
        c = (x - origin)**2 + y**2 + z**2 - obj.radius**2
        disc = b**2 - a * c
        root = (b - np.sqrt(np.maximum(disc, 0))) / a
        return np.where((disc >= 0) & (root > 0), root, np.inf)

    # 将光线转到刚体局部系，同三个轴向闭区间求交。
    cs, sn = cos(obj.roll), sin(obj.roll)
    hx, hy, hz = obj.half
    near, far = z - hz, z + hz
    for p, dp, h in (
        (cs * (x - origin) + sn * y, cs * dx + sn * dy, hx),
        (-sn * (x - origin) + cs * y, -sn * dx + cs * dy, hy),
    ):
        flat = dp == 0
        step = np.where(flat, 1, dp)
        t0, t1 = (p - h) / step, (p + h) / step
        near = np.maximum(near, np.where(flat, -np.inf, np.minimum(t0, t1)))
        far = np.minimum(far, np.where(flat, np.inf, np.maximum(t0, t1)))
        far = np.where(flat & (abs(p) > h), -np.inf, far)
    return np.where(near <= far, near, np.inf)


def _radiance(x, y, z, mean, amplitude, phase):
    tau = 2 * np.pi
    if phase is None:
        t = tau * x / .207
        pattern = .65 * np.sin(t + 1.2 * y) + .35 * np.cos(2 * t - 9 * y)
    else:
        pattern = (
            .34 * np.sin(tau * (3.1 * x + 1.2 * y) + 1.8 * np.sin(5 * y + phase))
            + .31 * np.cos(tau * (4.7 * x - 3.3 * y) + 2 * phase + 7 * x * y)
            + .23 * np.sin(tau * (8.3 * x + 3.39 * y + 2.5 * z) - phase)
            + .12 * np.cos(tau * (5.6 * y + 3.49 * z) + phase)
        )
    return mean + amplitude * pattern


def _trace(world, origin, u, v, *, light=False):
    dx, dy = (u - CX) / F, (v - CY) / F
    z = _depth(world[0][0], origin, dx, dy)
    label = np.zeros(z.shape, dtype=np.int8)
    for j, (obj, *_) in enumerate(world[1:], 1):
        hit = _depth(obj, origin, dx, dy)
        label[hit < z] = j
        z = np.minimum(z, hit)
    if not light:
        return z
    image = np.empty_like(z)
    for j, (_, *material) in enumerate(world):
        pick = label == j
        distance = z[pick]
        image[pick] = _radiance(origin + dx[pick] * distance, dy[pick] * distance,
                                distance, *material)
    return image


def _edge(d):
    cut = np.zeros(d.shape, dtype=bool)
    horizontal = np.abs(np.diff(d, axis=1)) >= 1
    vertical = np.abs(np.diff(d, axis=0)) >= 1
    cut[:, :-1] |= horizontal
    cut[:, 1:] |= horizontal
    cut[:-1, :] |= vertical
    cut[1:, :] |= vertical
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(cut, 1), (3, 3)
    ).any(axis=(-2, -1))


def render(index):
    """返回 (中心、左、右共三景灰度，中心射线真值)，参见 design.md。"""
    index = integer_index(index)
    if not 0 <= index < len(_WORLDS):
        raise ValueError("场景编号必须在 0 至 5 之间")
    world = _WORLDS[index]
    v, u = np.indices((H, W), dtype=np.float64)
    z = _trace(world, 0., u, v)
    d = F * B / z
    visible = []
    for origin in CAMERAS[1:]:
        side = u - origin * F / z
        first = _trace(world, origin, side, v)
        visible.append((side >= 0) & (side <= W - 1) & (abs(first - z) <= 1e-8))

    sv, su = np.indices((4 * H, 4 * W), dtype=np.float64)
    su, sv = (su + .5) / 4 - .5, (sv + .5) / 4 - .5
    images = np.empty((3, H, W), dtype=np.float64)
    for j, origin in enumerate(CAMERAS):
        light = _trace(world, origin, su, sv, light=True)
        noise = np.random.Generator(np.random.PCG64([273, index, j]))
        images[j] = light.reshape(H, 4, W, 4).mean(axis=(1, 3))
        images[j] += noise.uniform(-.003, .003, (H, W))
    return images, {"disparity": d, "visible": np.stack(visible), "edge": _edge(d)}
