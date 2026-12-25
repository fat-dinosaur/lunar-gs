"""E016 exact integer forward model. All 35 boxes are observed on their support."""
import numpy as np


N = 33
M = 2048  # projected position ticks per metre
X = np.arange(-8, 41, dtype=np.int64)
PIECES = 16 * (len(X) - 1)
EDGES = np.arange(-1, 35, dtype=np.int64) * M - M // 2


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _bounded(values, shape, low, high):
    return (type(values) is np.ndarray and values.dtype == np.int64
            and values.shape == shape and values.min() >= low and values.max() <= high)


def check_height(h64):
    require(_bounded(h64, (N, len(X)), -256, 256), "height out of range")
    require(np.abs(np.diff(h64, axis=1)).max() <= 16, "slope out of range")


def _integrate(h64, material, sign, offset):
    """Piecewise constant radiance integrated by an exact projected primitive."""
    require(type(offset) is int and 1 <= abs(offset) <= 8, "invalid shift")
    knots = X * M + 16 * (sign * h64 + offset)
    widths = np.diff(knots, axis=1)
    require((widths % 16 == 0).all() and widths.min() >= 1792 and widths.max() <= 2304,
            "invalid projected slope")
    ticks = np.repeat(widths // 16, 16, axis=1)
    right = knots[:, :1] + ticks.cumsum(axis=1)
    require(np.array_equal(right[:, 15::16], knots[:, 1:]), "incorrect interpolation")
    require((knots[:, 0] < EDGES[0]).all() and (right[:, -1] > EDGES[-1]).all(),
            "insufficient extent")
    index = np.stack([np.searchsorted(row, EDGES, side="right") for row in right])
    y = np.arange(N)[:, None]
    remain = right[y, index] - EDGES
    require(((remain > 0) & (remain <= ticks[y, index])).all(), "invalid partition")
    integral = (ticks * material).cumsum(axis=1)
    covered = np.diff(ticks.cumsum(axis=1)[y, index] - remain, axis=1)
    require((covered == M).all(), "incomplete box")
    return np.diff(integral[y, index] - remain * material[y, index], axis=1)


def observe(h64, material, shifts, noise):
    """Return int32 measured codes and all int64 raw box numerators over 2048."""
    check_height(h64)
    require(_bounded(material, (N, PIECES), 0, 4096), "invalid material")
    require(_bounded(noise, (2, N, N), -4, 4), "invalid noise")
    boxes = np.stack([_integrate(h64, material, sign, shift)
                      for sign, shift in zip((-1, 1), shifts, strict=True)])
    require(_bounded(boxes, (2, N, N + 2), 0, 4096 * M), "invalid box")
    raw = boxes[:, :, :-2] + 6 * boxes[:, :, 1:-1] + boxes[:, :, 2:]
    den = 8 * M
    rounded = (raw + noise * M + den // 2) // den
    codes = np.clip(rounded, 0, 4096)
    require(np.abs(codes * den - raw).max() <= den, "code error exceeds one")
    return np.ascontiguousarray(codes, dtype=np.int32), boxes
