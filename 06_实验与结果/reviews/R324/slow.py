"""R324. Small-raster scalar reference after inspection of implementation constants."""

from dataclasses import dataclass
from math import exp, hypot, isfinite
from statistics import median

import numpy as np

from direct import Camera, direct, projection


@dataclass
class Plane:
    anchor: float
    moved: bool
    center: float
    slope: np.ndarray
    moment: np.ndarray
    weight: float
    average: float


def neighbors(index, shape, radius):
    i, j = index
    for row in range(max(0, i - radius), min(shape[0], i + radius + 1)):
        for col in range(max(0, j - radius), min(shape[1], j + radius + 1)):
            yield row, col


def capped(anchor, delta):
    cap = min(0.6, anchor * 0.25)
    return anchor + max(-cap, min(delta, cap))


def estimate(a, b, *, reset=True, lamps=True, discount=True, ridge=1 / 16):
    """Fit using weighted observations and two extra rows, no normal equations."""
    seed = {}
    for p in np.ndindex(a.shape):
        values = [float(x[p]) for x in (a, b) if isfinite(x[p])]
        if values:
            lo, hi = min(values), max(values)
            seed[p] = (lo + hi) / 2 if hi - lo <= 1 else hi
    anchor, moved, weight = seed.copy(), set(), {}
    for p, d in seed.items():
        hood = [seed[t] for t in neighbors(p, a.shape, 1) if t != p and t in seed]
        if reset and len(hood) >= 6:
            mid = median(hood)
            if (abs(d - mid) > 4 and sum(abs(x - mid) <= 1.5 for x in hood) >= 6
                    and sum(abs(x - d) <= 1.5 for x in hood) <= 1):
                anchor[p] = mid
                moved.add(p)
        both = all(abs(x[p] - anchor[p]) <= 1 for x in (a, b))
        weight[p] = 1.0 if both or not lamps else 0.5
        if discount and p in moved:
            weight[p] = 0.25

    result = {}
    for (i, j), d in anchor.items():
        samples = []
        for r, c in neighbors((i, j), a.shape, 3):
            if (r, c) in anchor and abs(anchor[r, c] - d) <= 2:
                x, y = c - j, r - i
                samples.append((x, y, anchor[r, c] - d, weight[r, c] * exp(-(x*x+y*y)/8)))
        X = np.array(samples)
        w = X[:, 3] / X[:, 3].sum()
        A = np.column_stack([np.ones(len(w)), X[:, :2]])
        design = np.vstack([A * np.sqrt(w[:, None]), np.eye(3)[1:] * np.sqrt(ridge)])
        obs = np.r_[X[:, 2] * np.sqrt(w), 0., 0.]
        g = np.linalg.lstsq(design, obs, rcond=None)[0][1:]
        length = hypot(*g)
        if length > min(0.75, d * 0.15):
            g *= min(0.75, d * 0.15) / length
        center = capped(d, w @ (X[:, 2] - X[:, :2] @ g))
        S = 0.25 * np.eye(2) + 0.5 * (X[:, :2].T * w) @ X[:, :2]
        p = i, j
        result[p] = Plane(d, p in moved, center, g, S, weight[p], capped(d, w @ X[:, 2]))
    return result

def rays(planes, shape, cam=Camera(), radius=1):
    """All geometrically occupied pairs. The gate is checked after the 3-D trace."""
    for p, target in planes.items():
        for t in neighbors(p, shape, radius):
            if t not in planes:
                continue
            f = planes[t]
            args = t[::-1], p[::-1], f.center, f.slope, f.moment
            hit = direct(cam, *args)
            predicted = projection(*args)
            accepted = abs(hit[0] - target.anchor) <= 1.5
            yield p, t, hit, predicted, accepted


def read(planes, shape, records):
    names = ("G", "P", "U", "I", "2D", "fixed_ratio", "G2")
    totals = {k: np.zeros((*shape, 2)) for k in names}
    for p, t, (d, q, g, _), (d2, _, g2), ok in records:
        if not ok:
            continue
        f = planes[t]
        x, y = p[1] - t[1], p[0] - t[0]
        weights = {"G2": g}
        if max(abs(x), abs(y)) <= 1:
            ratio = (f.center / d) ** 2
            weights.update(G=g, P=max(0, 1 - q / 4) ** 2, U=1.0,
                           I=exp(-0.5 * (x*x+y*y) * ratio), **{"2D": g2},
                           fixed_ratio=exp(-0.5 * q / ratio))
        for k, value in weights.items():
            totals[k][p] += value * f.weight * np.array([d2 if k == "2D" else d, 1.0])

    out = {k: np.full(shape, np.nan) for k in names}
    for k, sums in totals.items():
        for p, f in planes.items():
            assert sums[p][1] > 0
            out[k][p] = capped(f.anchor, sums[p][0] / sums[p][1] - f.anchor)
    return out
