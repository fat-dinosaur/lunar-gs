"""R398 独立人工双目条件。make() 仅生成内存数组，不执行估计或读写文件。"""

import numpy as np


_H, _W = 64, 144
_F, _B = 138.0, 0.076
_CX, _CY = (_W - 1) / 2, (_H - 1) / 2
_P = 4.75
_DELTA = (1.0 - 0.016) * _P

_PLATE = (12.65, -0.021, 0.009)
_FLOOR = (6.35, 0.017, -0.014)
_BANDS = (14.72, -0.009, 0.014)
_LOW = (8.5 - _DELTA / 2, 0.016, 0.011)
_HIGH = (8.5 + _DELTA / 2, 0.016, 0.011)


def _disp(plane, u, y):
    """u 是连续左像素列坐标，y 是相对主点的纵偏移。"""
    a, b, c = plane
    return a + b * (u - _CX) + c * y


def _inverse(plane, r, y):
    """在指定平面上将连续右坐标还原为该物点的连续左坐标。"""
    a, b, c = plane
    return _CX + (r - _CX + a + c * y) / (1.0 - b)


def _plate(u, y):
    full = (np.abs(y) < 24.9) & (u >= 53.3 + 0.22 * y) & (u < 100.6 - 0.16 * y)
    slot = (np.abs(y) < 13.3) & (u >= 74.17 - 0.11 * y) & (u < 79.57 - 0.11 * y)
    return full & ~slot


def _bands(u, y):
    first = (u >= 34.3 + 0.16 * y) & (u < 42.6 + 0.16 * y)
    second = (u >= 101.1 - 0.23 * y) & (u < 113.4 - 0.23 * y)
    return first | second


def _distance(u, y):
    """到矩形核心的棋盘距离，含边界的核心内取零。"""
    return np.maximum(0.0, np.maximum(np.abs(u - _CX) - 24.0, np.abs(y) - 16.0))


def _texture(u, y, front, periodic, wash):
    """左像素参数化的固定表面纹理，不随观察眼改变。"""
    t = 2.0 * np.pi
    if periodic and not front:
        phase = t * (u / _P + 0.11 * np.sin(t * y / 23.0) + y / 41.0)
        s = (0.19 + 0.04 * np.sin(t * y / 13.0)) * np.cos(phase)
        s += 0.07 * np.sin(2.0 * phase + t * y / 17.0)
        s += 0.06 * np.sin(t * y / 8.9)
    else:
        k = 1.0 if front else -1.0
        s = 0.12 * np.cos(t * (u + 0.23 * k * y) / 5.83 + 0.67 * k)
        s += 0.10 * np.sin(t * (u - 0.91 * k * y) / 9.17 - 1.14 * k)
        s += 0.08 * np.cos(t * (u + 1.37 * k * y) / 16.73 + 2.21 * k)
        s += 0.06 * np.sin(t * (y - 0.15 * k * u) / 6.47 + 0.32 * k)
    if wash:
        s *= 0.01 + 0.99 * np.minimum(1.0, _distance(u, y) / 4.0)
    return 0.5 + s


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def _previous(seed, u, y, front, d, periodic):
    """固定块级缺测和系统误差。旧估计的支撑不读取共视真值。"""
    rng = _rng(seed)
    block = rng.permutation(72).reshape(8, 9).repeat(8, axis=0).repeat(16, axis=1)
    index = rng.integers(0, 4, size=(_H // 2, _W // 2))
    selected = np.zeros((_H, _W), dtype=bool)
    i, j = np.indices(index.shape)
    selected[2 * i + index // 2, 2 * j + index % 2] = True
    selected &= block >= 12
    if periodic:
        # 相同的历史分支选择，和本场选用的背景真值无关。
        back = np.where(block < 42, _disp(_LOW, u, y), _disp(_HIGH, u, y))
        prior = np.where(front, _disp(_BANDS, u, y), back)
    else:
        bias = np.where(block < 18, 2.25, np.where(block < 24, -2.25, 0.0))
        prior = d + bias
    return np.where(selected, prior + rng.uniform(-0.16, 0.16, u.shape), np.nan)


def _scene(*, periodic=False, high=False, wash=False):
    v, u = np.indices((_H, _W), dtype=np.float64)
    y = v - _CY
    if periodic:
        foreground, background = _BANDS, (_HIGH if high else _LOW)
        support, seed = _bands, 7401
    else:
        foreground, background = _PLATE, _FLOOR
        support, seed = _plate, 5301

    front = support(u, y)
    d = np.where(front, _disp(foreground, u, y), _disp(background, u, y))
    r = u - d
    # 共视在真实连续投影处求值。无需将 r 舍入到图像采样点。
    at_right = support(_inverse(foreground, r, y), y)
    visible = (r >= 0.0) & (r <= _W - 1) & (at_right == front)

    def image(uf, ub, noise_seed):
        signal = np.where(
            support(uf, y),
            _texture(uf, y, True, periodic, wash),
            _texture(ub, y, False, periodic, wash),
        )
        return signal + _rng(noise_seed).uniform(-0.014, 0.014, u.shape)

    left = image(u, u, seed + 1)
    # 右图按整数 r 独立采样。周期背景的两支逆像差恰为一周期，
    # 统一取负支代表，保证背景浮点求值路径相同。前景按自己的层求交。
    representative = _LOW if periodic else background
    right = image(_inverse(foreground, u, y), _inverse(representative, u, y), seed + 2)
    old = _previous(seed, u, y, front, d, periodic)

    tag = front.astype(np.int32)
    if not periodic:
        tag[_distance(u, y) == 0.0] |= 2
    for offset in (-2, -1, 1, 2):
        neighbor = support(np.clip(u + offset, 0, _W - 1), y)
        tag[neighbor != front] |= 4

    return {
        "left": left, "right": right, "old": old,
        "d": d, "visible": visible, "tag": tag,
        "f": _F, "B": _B, "cx": _CX, "cy": _CY,
    }


def make() -> dict[str, dict]:
    """返回各场的独立数组。评估字段 d、visible 和 tag 不得输入算法。"""
    return {
        "relief": _scene(),
        "wash": _scene(wash=True),
        "phase_a": _scene(periodic=True),
        "phase_b": _scene(periodic=True, high=True),
    }
