"""Independent development-only support replay. No truth or observation generator imports."""
from itertools import product

import numpy as np


def require(x, why):
    if not np.all(x):
        raise ArithmeticError(why)


def _fields(cx, cy):
    # Absolute-coordinate construction. Batch all metrics and parameters of one center.
    y, x = np.indices((33, 33), dtype=np.int16)
    dx, dy = x-cx, y-cy
    offsets = np.array(list(product(range(-3, 4), repeat=2)), dtype=np.int16)
    def metrics(a, b):
        n = a*a+b*b
        e = np.sqrt(n).astype(np.int16)
        require((e**2 <= n) & (n < (e+1)**2), "sqrt")
        return np.stack((e, np.maximum(abs(a), abs(b))))
    r = metrics(dx, dy)[:, None, None, None, None, None]
    sub = metrics(dx-offsets[:, 0, None, None], dy-offsets[:, 1, None, None])[::-1]
    sub = sub[:, None, None, None, :, None]
    R = np.array([11, 12, 13], dtype=np.int16)[None, :, None, None, None, None, None, None]
    K = np.array([2, 3], dtype=np.int16)[None, None, :, None, None, None, None, None]
    W = np.array([10, 11, 12], dtype=np.int16)[None, None, None, :, None, None, None, None]
    S = np.array([4, 5, 6], dtype=np.int16)[None, None, None, None, None, :, None, None]
    full = W*np.maximum(0, R-np.maximum(K, r)) + (14-W)*np.maximum(0, S-sub)
    return full.reshape(5292, 33, 33), dx**2+dy**2 <= 4


def audit_shapes(initial, linked, registered, intervals):
    """Enumerate every signed key, including both signs when the box meets the plane."""
    # E016 endpoints in 1/256 m are exact. No inward rounding in this replay.
    z = (initial*256).astype(np.int16)
    a, b = (np.asarray(h*256, dtype=np.int16)-z for h in linked.envelope_m())
    gaps = [(y, x, row[x]) for y, row in enumerate(linked.rows) for x in range(33)
            if len(row[x]) > 1]
    expected = [registered.support, intervals.support]
    parts = [[], []]
    branches = [{}, {}]
    # Sign-independent shape construction. Different order of operations from inference.
    for k in range(25):
        f, disk = _fields(14+k//5, 14+k%5)
        for s, sign in enumerate((-1, 1)):
            l, h = (a, b) if sign == 1 else (-b, -a)
            # Full-grid dense comparison, in 1/256 m, every parameter of each sign.
            test = f*4
            mask = ((test >= l) & (test <= h)).all(axis=(1, 2))
            require(mask == expected[0].mask[s, k], "registered candidates")
            tight = mask.copy()
            if mask.any():
                for y, x, spans in gaps:
                    value = z[y, x] + sign*test[:, y, x]
                    ok = np.zeros(5292, dtype=bool)
                    for left, right in spans:
                        ok |= (left <= value) & (value <= right)
                    tight &= ok
            require(tight == expected[1].mask[s, k], "interval candidates")
            for i, selected in enumerate((mask, tight)):
                if not selected.any():
                    continue
                if i == 1 and np.array_equal(tight, mask):
                    parts[1].append(parts[0][-1])
                    branches[1][sign, k] = branches[0][sign, k]
                    continue
                value = f[selected]*sign
                d = value[:, :, [12, 20, 8, 24, 4, 28]] - value[:, :, 16:17]
                parts[i].append((value.min(0), value.max(0), d.min(0), d.max(0)))
                branches[i][sign, k] = int(abs(value[:, disk].sum(axis=1)).max())*(1 << 34)
    for i, sup in enumerate(expected):
        require(branches[i] == sup.branches, "true-center caps")
        for agg, group, actual in zip((np.min, np.max, np.min, np.max), zip(*parts[i]),
                                      (sup.low, sup.high, sup.dl, sup.dh)):
            require(agg(group, axis=0).astype(np.int64)*(1 << 34) == actual, "support extrema")


def audit_action(initial, result):
    """All-pairs closure of difference constraints, including mixed-direction actions."""
    q = 1 << 40
    v = ((result.height_m-initial)*q).astype(np.int64)
    z = (initial*q).astype(np.int64)
    s = result.support
    # Source index 33. Distances bound differences v[to]-v[from].
    d = np.full((33, 34, 34), 1 << 52, dtype=np.int64)
    idx = np.arange(34)
    d[:, idx, idx] = 0
    d[:, 33, :33] = np.maximum(0, s.low)
    d[:, :33, 33] = np.maximum(0, -s.high)
    for i in range(32):
        dz = z[:, i+1]-z[:, i]
        d[:, i, i+1], d[:, i+1, i] = q//4-dz, q//4+dz
    for i, j in enumerate((12, 20, 8, 24, 4, 28)):
        d[:, 16, j] = np.maximum(0, s.dl[:, i])
        d[:, j, 16] = np.maximum(0, -s.dh[:, i])
    for k in range(34):
        d = np.minimum(d, d[:, :, [k]]+d[:, [k], :])
    require(v == d[:, 33, :33]-d[:, :33, 33], "all-pairs maximum")
    p = np.column_stack([v, np.zeros(33, dtype=np.int64)])
    require(p[:, None, :]-p[:, :, None] <= d, "difference support")
