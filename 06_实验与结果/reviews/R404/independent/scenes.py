"""R404 独立合成双目。make() 仅在内存生成，评分字段不得交给算法。"""

import numpy as np


_H, _W = 56, 128


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def _texture(x, y, p=0.0):
    """同一物面按左相机的连续投影坐标着色。"""
    return (
        0.5
        + 0.160 * np.sin(0.41 * x + 0.16 * y + p)
        + 0.120 * np.cos(0.81 * x - 0.34 * y - 1.7 * p)
        + 0.102 * np.sin(0.018 * x * y + 0.26 * x + 1.3 * p)
        + 0.073 * np.cos(0.004 * x * x - 0.67 * y + 2.1 * p)
    )


def _anchors(rng):
    keep = np.zeros((_H, _W), dtype=bool)
    for row in keep:
        for start in range(16, _W, 28):
            row[start + rng.choice(28, size=8, replace=False)] = True
    return keep


def _isolated(rng, eligible, count):
    free = eligible.copy()
    errors = np.zeros_like(free)
    for _ in range(count):
        y, x = np.unravel_index(rng.choice(np.flatnonzero(free)), free.shape)
        errors[y, x] = True
        free[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = False
    return errors


def _pack(left, right, old, d, tag, hidden=None):
    r = np.arange(_W) - d
    visible = (r >= 0.0) & (r <= _W - 1)
    if hidden is not None:
        visible &= ~hidden
    return dict(
        left=left, right=right, old=old, d=d, visible=visible, tag=tag,
        f=128.0, B=0.08, cx=63.5, cy=27.5,
    )


def _front(x, y):
    rng = _rng(71281)
    keep = _anchors(rng)
    bad = _isolated(rng, keep, 160)
    field = _texture(np.arange(160), y[:, :1])
    order = np.argsort(field, axis=1, kind="stable")
    levels = np.argsort(order, axis=1) / 159.0
    d = np.full(x.shape, 8.0)
    old = np.where(keep, d, np.nan)
    old[bad] += rng.choice([-3.0, 3.0], size=bad.sum())
    tag = np.zeros(x.shape, dtype=np.uint8)
    tag[bad] = 2
    return _pack(levels[:, :_W].copy(), levels[:, 8:8 + _W].copy(), old, d, tag)


def _band(x, y, shift):
    keep = _anchors(_rng(39143))
    band = (16 <= y) & (y < 40)
    d = np.where(band, float(shift), 9.0)

    def photo(q):
        phase = (np.pi / 3.0) * (q % 6)
        periodic = 0.5 + 0.31 * np.sin(phase + 0.19 * y) + 0.13 * np.cos(2 * phase)
        return np.where(band, periodic, _texture(q, y, 1.2))

    old = np.where(band, np.where(x < 72, 12.0, 6.0), 9.0)
    old[~keep] = np.nan
    tag = np.zeros(x.shape, dtype=np.uint8)
    tag[band] = 4
    tag[keep & (old != d)] |= 1
    return _pack(photo(x), photo(x + d), old, d, tag)


def _plane(x, y):
    rng = _rng(52613)
    keep = _anchors(rng)
    block = keep & (44 <= x) & (x < 100) & (14 <= y) & (y < 42)
    guard = (43 <= x) & (x < 101) & (13 <= y) & (y < 43)
    bad = _isolated(rng, keep & ~guard, 80)
    intercept = 9.5 - 63.5 / 24 + (y - 27.5) / 40
    d = x / 24 + intercept
    q = (x + intercept) * (24 / 23)
    left = _texture(x, y, 0.75)
    right = 0.91 * _texture(q, y, 0.75) + 0.03
    old = np.where(keep, d + rng.uniform(-1 / 64, 1 / 64, x.shape), np.nan)
    old[block] = d[block] - 2.75
    old[bad] = d[bad] + rng.choice([-2.25, 2.25], size=bad.sum())
    tag = np.zeros(x.shape, dtype=np.uint8)
    tag[block] = 1
    tag[bad] = 2
    return _pack(left, right, old, d, tag)


def _layers(x, y):
    keep = _anchors(_rng(85717))
    active = (6 <= y) & (y < 50)
    a, b = 46 + y // 4, 74 + y // 3

    def on_front(q):
        return active & (a <= q) & (q < b)

    front = on_front(x)
    # 右眼逐射线先查近层，右眼独见的远层区域也直接从远层取样。
    left = np.where(front, _texture(x, y, 2.8), _texture(x, y, 0.4))
    right = np.where(on_front(x + 14), _texture(x + 14, y, 2.8),
                     _texture(x + 5, y, 0.4))
    d = np.where(front, 14.0, 5.0)
    hidden = ~front & on_front(x - 5 + 14)
    bad = keep & (10 <= y) & (y < 46) & (a - 15 <= x) & (x < a + 11)
    old = np.where(keep, d, np.nan)
    old[bad] = 19.0 - d[bad]
    tag = np.zeros(x.shape, dtype=np.uint8)
    tag[bad] = 1
    edge = ((a - 11 <= x) & (x < a + 2)) | ((b - 2 <= x) & (x < b + 2))
    tag[active & edge] |= 16
    return _pack(left, right, old, d, tag, hidden)


def _ridge(x, y):
    rng = _rng(26437)
    keep = _anchors(rng)
    c = 65 + 6 * np.sin((2 * np.pi / _H) * (y - 8))
    d = 12 - np.abs(x - c) / 10
    q = np.where(x < c - 12, (x + 12 - c / 10) / 0.9, (x + 12 + c / 10) / 1.1)
    weak = (14 <= y) & (y < 42)

    def photo(u):
        sample = _texture(u, y, 1.8)
        sample = np.where(weak, 0.5 + (sample - 0.5) / 64, sample)
        noisy = sample + rng.uniform(-1 / 255, 1 / 255, x.shape)
        return np.rint(255 * np.clip(noisy, 0, 1)) / 255

    left, right = photo(x), photo(q)
    old = np.where(keep, d + rng.uniform(-1 / 64, 1 / 64, x.shape), np.nan)
    tag = np.zeros(x.shape, dtype=np.uint8)
    tag[weak] = 8
    return _pack(left, right, old, d, tag)


def make() -> dict[str, dict]:
    """按固定插入次序返回独立数组。场名、顺序、d、visible、tag 只供评分。"""
    y, x = np.indices((_H, _W))
    return {
        "K": _front(x, y),
        "L": _band(x, y, 6),
        "M": _plane(x, y),
        "N": _layers(x, y),
        "P": _band(x, y, 12),
        "Q": _ridge(x, y),
    }
