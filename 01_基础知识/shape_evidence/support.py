"""Exact supports. Row y, column x. Absolute inputs in 2^-40 m. No observation IO."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import isqrt

import numpy as np

N = 33
T = 1 << 40
U = T // 64
B = T // 4
X, Y = np.meshgrid(np.arange(N, dtype=np.int64), np.arange(N, dtype=np.int64))
CENTERS = tuple(product(range(14, 19), repeat=2))
SIGNS = (-1, 1)
J = np.array([12, 20, 8, 24, 4, 28])
RADII = abs(J - 16).astype(np.int64)
INNER = np.stack([(X-x)**2 + (Y-y)**2 <= 4 for x, y in CENTERS])
RING = np.stack([np.isin(np.maximum(abs(X-x), abs(Y-y)), [13, 14]) for x, y in CENTERS])
PARAMS = tuple(product(range(2), range(11, 14), (2, 3), (10, 11, 12),
                       range(-3, 4), range(-3, 4), (4, 5, 6)))


def check(ok, reason):
    if not np.all(ok):
        raise ValueError(reason)


def ticks(x):
    if type(x) is not np.ndarray or x.dtype.kind != "f" or x.dtype.itemsize != 8:
        raise TypeError("expected float64 ndarray")
    check(x.shape == (N, N) and np.isfinite(x).all() and abs(x).max() <= 4, "bad height map")
    a = x * T
    check(a == np.rint(a), "heights must lie on 2^-40 m grid")
    return a.astype(np.int64)


def inputs(initial, lower, upper):
    z, a, b = map(ticks, (initial, lower, upper))
    check(a <= b, "inverted endpoints")
    p, q = z[0, 1] - z[0, 0], z[1, 0] - z[0, 0]
    mid = z[16, 16]
    check(abs(p) in (U, 2*U) and abs(q) in (U, 2*U)
          and abs(mid) <= 16*U and mid % U == 0, "invalid E016 plane")
    check(z == mid + (X-16)*p + (Y-16)*q, "non-affine initial")
    return z, a, b


def diff(a):
    return a[..., J] - a[..., [16]]


@dataclass
class Support:
    low: np.ndarray                   # residual t - z, in 2^-40 m
    high: np.ndarray
    dl: np.ndarray                    # contrast of residual, in SIDES order
    dh: np.ndarray
    branches: dict                    # (sign, center index) -> max inner sum magnitude
    mask: np.ndarray | None = None    # all parameter tuples, including ties


def independent(lo, hi, branches, mask=None):
    return Support(lo, hi, lo[:, J]-hi[:, [16]], hi[:, J]-lo[:, [16]], branches, mask)


def propagate(a, b):
    # Exact Lipschitz closure by two cumulative sweeps, last axis only.
    x = B * X
    a = np.maximum.accumulate(a+x, axis=-1) - x
    b = np.minimum.accumulate(b-x, axis=-1) + x
    a = np.maximum.accumulate((a-x)[..., ::-1], axis=-1)[..., ::-1] + x
    b = np.minimum.accumulate((b+x)[..., ::-1], axis=-1)[..., ::-1] - x
    return a, b


def continuous(z, a, b, family):
    if family == "box":
        lo, hi = propagate(a, b)
        check(lo <= hi, "no slope support")
        return independent(a-z, b-z, {})
    if family not in ("signed", "annulus"):
        raise ValueError("unknown family")
    branches = {}
    parts = []
    for sign in SIGNS:
        l, h = (np.maximum(a, z), b) if sign == 1 else (a, np.minimum(b, z))
        if np.any(l > h):
            continue
        if family == "annulus":
            l = np.where(RING, np.maximum(l, z), l)
            h = np.where(RING, np.minimum(h, z), h)
        else:
            l, h = l[None], h[None]
        l, h = propagate(l, h)
        keep = np.flatnonzero((l <= h).all(axis=(1, 2)))
        if not len(keep):
            continue
        for k in keep:
            if family == "annulus":
                end = (h[k]-z) if sign > 0 else (z-l[k])
                branches[sign, int(k)] = int(end[INNER[k]].sum())
            else:
                branches[sign, None] = None
        l, h = l[keep], h[keep]
        dl = np.maximum(l[..., J]-h[..., [16]], -B*RADII)-diff(z)
        dh = np.minimum(h[..., J]-l[..., [16]], B*RADII)-diff(z)
        parts.append((l.min(0)-z, h.max(0)-z, dl.min(0), dh.max(0)))
    check(bool(parts), "empty continuous family")
    return Support(*(f(v, axis=0) for f, v in zip(
        (np.min, np.max, np.min, np.max), zip(*parts))), branches)


@lru_cache(maxsize=1)
def templates():
    """Observation-independent H in 1/64 m. Relative coordinates -18..18."""
    x, y = np.meshgrid(np.arange(-18, 19), np.arange(-18, 19))
    lut = np.asarray([isqrt(n) for n in range(2*21*21+1)])
    data = np.empty((37, 37, len(PARAMS)), dtype=np.uint8)
    for square in (0, 1):
        def radius(x, y, metric):
            return np.maximum(abs(x), abs(y)) if metric else lut[x*x+y*y]
        main = radius(x, y, square)
        small = np.stack([np.maximum(0, s-radius(x-i, y-j, 1-square))
                          for i, j, s in product(range(-3, 4), range(-3, 4), (4, 5, 6))], axis=-1)
        for r, k, w in product(range(11, 14), (2, 3), range(10, 13)):
            n = PARAMS.index((square, r, k, w, -3, -3, 4))
            block = w*np.clip(r-main, 0, r-k)[..., None] + (14-w)*small
            check((block >= 0) & (block <= 144), "template overflow")
            data[..., n:n+147] = block
    tables = data, data.min(-1), data.max(-1), data[x*x+y*y <= 4].sum(0, dtype=np.int64)
    for array in tables:
        array.flags.writeable = False
    return tables


def shapes(z, a, b, holes=None):
    data, mins, maxs, sums = templates()
    mask = np.zeros((2, len(CENTERS), len(PARAMS)), dtype=bool)
    branches = {}
    low = np.full((N, N), 999, dtype=np.int64)
    high = -low
    dl, dh = low[:, J], high[:, J]
    for s, sign in enumerate(SIGNS):
        l, h = (a-z, b-z) if sign == 1 else (z-b, z-a)
        l, h = -((-l)//U), h//U
        if (l > h).any() or (l > 144).any() or (h < 0).any():
            continue
        for k, (x, y) in enumerate(CENTERS):
            pos = np.s_[18-y:51-y, 18-x:51-x]
            table, m, M = data[pos], mins[pos], maxs[pos]
            if (l > M).any() or (h < m).any():
                continue
            take = mask[s, k]
            take.fill(True)
            for constraint, edge, test in ((l > m, l, np.greater_equal), (h < M, h, np.less_equal)):
                if constraint.any():
                    take &= test(table[constraint], edge[constraint, None].astype(np.uint8)).all(0)
                if not take.any():
                    break
            if holes and take.any():
                for row, col, intervals in holes:
                    values = z[row, col] + sign*U*table[row, col].astype(np.int64)
                    ok = np.zeros_like(take)
                    for left, right in intervals:
                        ok |= (left <= values) & (values <= right)
                    take &= ok
                    if not take.any():
                        break
            if not take.any():
                continue
            branches[sign, k] = int(sums[take].max())*U
            if take.all():
                field = table
            else:
                field = table[..., take]
                m, M = field.min(-1), field.max(-1)
            delta = field[:, J, :].astype(np.int16) - field[:, [16], :]
            p, q = delta.min(-1), delta.max(-1)
            if sign < 0:
                m, M, p, q = -M.astype(np.int16), -m.astype(np.int16), -q, -p
            np.minimum(low, m, out=low)
            np.maximum(high, M, out=high)
            np.minimum(dl, p, out=dl)
            np.maximum(dh, q, out=dh)
    check(bool(branches), "empty registered family")
    mask.flags.writeable = False
    return Support(low*U, high*U, dl*U, dh*U, branches, mask)
