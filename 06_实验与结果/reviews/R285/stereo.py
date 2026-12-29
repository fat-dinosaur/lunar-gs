"""R285: compare three visibility explanations using independent stereo costs."""
from pathlib import Path
import sys

import numpy as np

# Allow loading this file by absolute path or as a sibling of the R273 package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from R273.upstream import D, SIDES, image_costs, paths
finally:
    sys.path.pop(0)

ARMS = ("left", "right", "trim", "front", "reverse", "guard", "wide")


def pair_cost(reference, target, shift):
    """R273.image_costs for one directed pair; shift=+/-2 doubles the baseline."""
    h, w = reference.shape
    v, u = np.indices(reference.shape)
    x = u[..., None] + shift * D
    i = np.floor(x).astype(int)
    frac = x - i
    sample = ((1 - frac) * target[v[..., None], i.clip(0, w - 1)]
              + frac * target[v[..., None], (i + 1).clip(0, w - 1)])
    raw = np.minimum(np.abs(sample - reference[..., None]), .16)
    valid = (x >= 0) & (x <= w - 1)
    num, den = np.zeros_like(raw), np.zeros_like(raw)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            y1, x1 = (v + dy).clip(0, h - 1), (u + dx).clip(0, w - 1)
            delta = (reference[y1, x1] - reference) / .055
            weight = np.exp(-.5 * (dy**2 + dx**2 + delta**2))
            ww = weight[..., None] * valid[y1, x1]
            num += ww * raw[y1, x1]
            den += ww
    return np.where(valid, num / np.maximum(den, 1.e-10), .06)


def margins(reverse, side):
    """Minimum relative cost of a consistent or nearer match at each side ray."""
    q = np.minimum(reverse - reverse.min(axis=-1, keepdims=True), .08)
    consistent = q.copy()
    np.minimum(consistent[..., 1:], q[..., :-1], out=consistent[..., 1:])
    np.minimum(consistent[..., :-1], q[..., 1:], out=consistent[..., :-1])
    closer = np.full_like(q, .08)
    closer[..., :-2] = np.minimum.accumulate(q[..., :1:-1], axis=-1)[..., ::-1]

    # Read two adjacent *side* rays after minimizing. Never rasterize a depth map.
    y, x = np.indices(q.shape[:2])
    z = x[..., None] + side * D
    left = np.floor(z).astype(int)
    f = z - left
    w = q.shape[1]
    valid = (z >= 0) & (z <= w - 1)
    k = np.arange(len(D))

    def read(a, fill):
        lo = a[y[..., None], left.clip(0, w - 1), k]
        hi = a[y[..., None], (left + 1).clip(0, w - 1), k]
        return np.where(valid, (1 - f) * lo + f * hi, fill)

    return read(consistent, 0.), read(closer, .08)


def price(cost, visible, front, arm):
    if arm == "trim":
        return cost, np.full_like(cost, .018)
    matched = cost if arm == "front" else cost + .5 * visible
    occluded = .018 + front + np.clip(.02 + front - visible, 0., .02)
    return matched, occluded


def states(a, h):
    """Both visible, only left visible, only right visible. No double rejection."""
    return .5 * np.stack((a[0] + a[1], a[0] + h[1], h[0] + a[1]))


def winner(cost, ref):
    return D[paths(cost, ref).argmin(-1)]


def predict(images, arm="reverse"):
    """Return a dense disparity image in single-baseline px. No scene identifier."""
    x = np.asarray(images, dtype=np.float64)
    if (x.shape != (3, 56, 104) or not np.isfinite(x).all()
            or x.min() < 0 or x.max() > 1 or arm not in ARMS):
        raise ValueError("expected rectified center/left/right grayscale images and a known arm")
    center = x[0]
    if arm in ("left", "right"):
        i = int(arm == "right")
        return winner(pair_cost(center, x[i + 1], SIDES[i]), center)

    costs = image_costs(x)
    matched, occluded = [], []
    for i, s in enumerate(SIDES):
        v = f = None
        if arm != "trim":
            side = x[i + 1]
            reverse = pair_cost(side, center, -s)
            if arm == "wide":
                reverse = (2 * reverse + pair_cost(side, x[2 - i], -2 * s)) / 3
            v, f = margins(paths(reverse, side), s)
        a, h = price(costs[i], v, f, arm)
        matched.append(a)
        occluded.append(h)
    output = winner(states(matched, occluded).min(axis=0), center)
    if arm == "guard":
        seed = winner(costs.mean(axis=0), center)
        keep = np.logical_and.reduce([np.abs(winner(c, center) - seed) <= .5 for c in costs])
        output[keep] = seed[keep]
    return output
