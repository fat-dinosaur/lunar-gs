"""R297. One stack only. No truth, scenario identifiers, or hidden masks."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from R273.upstream import D, SIDES, image_costs, paths
    from R285 import stereo
    from R286 import solver
finally:
    sys.path.pop(0)

ARMS = ("seed", "reverse", "witness", "main", "rays", "open", "far", "two", "rays_open")


def vertical(cost, guide):
    """Two paths with identical penalties to R273, along image columns."""
    total = np.zeros_like(cost)
    for step in (1, -1):
        c, ref, out = cost[::step], guide[::step], total[::step]
        last = c[0]
        out[0] += last
        for i in range(1, len(c)):
            cap = .012 + .043 * np.exp(-np.abs(ref[i] - ref[i-1]) / .05)
            prev = last - last.min(axis=-1, keepdims=True)
            best = np.minimum(prev, cap[:, None])
            best[:, 1:] = np.minimum(best[:, 1:], prev[:, :-1] + .008)
            best[:, :-1] = np.minimum(best[:, :-1], prev[:, 1:] + .008)
            last = c[i] + best
            out[i] += last
    return total / 2.


def pull(cost, side):
    """Two-volume control: interpolate existing forward costs on reverse rays."""
    _, w, _ = cost.shape
    p = np.arange(w)[:, None] - side * D
    j = np.floor(p).astype(int)
    f, k = p - j, np.arange(len(D))
    a = cost[:, j.clip(0, w-1), k]
    b = cost[:, (j+1).clip(0, w-1), k]
    return np.where((p >= 0) & (p <= w-1), (1-f)*a + f*b, .06)


def segments(volume, side):
    """A common short segment must explain both bracketing rays at a half-pixel."""
    relative = np.minimum(.08, volume - volume.min(axis=-1, keepdims=True))
    visible, front = stereo.margins(volume, side)
    left, right = relative[:, :-1], relative[:, 1:]
    # Midpoint configuration with both endpoints in the same interval.
    # equal[k] = (k,k); step[k] = better of (k,k+1) and (k+1,k).
    equal = .5 * (left + right)
    step = .5 * np.minimum(left[..., :-1] + right[..., 1:],
                           left[..., 1:] + right[..., :-1])
    near = equal.copy()
    near[..., :-1] = np.minimum(near[..., :-1], step)
    suffix = np.minimum.accumulate(near[..., ::-1], axis=-1)[..., ::-1]
    for k in range(1, len(D), 2):
        lo = np.floor(np.arange(volume.shape[1]) + side * D[k]).astype(int)
        valid = (lo >= 0) & (lo + 1 < volume.shape[1])
        # Minimum over |label0-label1|<=1 and both in [k-1,k+1].
        vm = np.minimum(equal[..., k-1:k+2].min(-1), step[..., k-1:k+1].min(-1))
        visible[:, valid, k] = vm[:, lo[valid]]
        if k+2 < len(D):
            front[:, valid, k] = suffix[:, lo[valid], k+2]
    return visible, front


def get_at(a, label):
    return np.take_along_axis(a, label[..., None], -1)[..., 0]


def license_move(seed, request, cost, visible, front, arm):
    """Reject near moves unless new depth has support and seed interval lacks it."""
    if arm in ("open", "rays_open"):
        return request
    # .008 is the unit-step path penalty; .018 is the existing occlusion price.
    seen = (visible <= .008) & (cost <= .018)
    behind = (front <= .008)
    plausible = seen.any(0) & (seen | behind).all(0)
    old = get_at(plausible, seed)
    for shift in (-1, 1):
        old |= get_at(plausible, (seed + shift).clip(0, len(D)-1))
    anchored = get_at(seen.all(0), seed)
    accept_near = (request > seed) & get_at(plausible, request) & ~old
    if arm == "far":
        accept_near[:] = False
    accept_far = (request < seed) & ~anchored
    return np.where(accept_near | accept_far, request, seed)


def proposal(images, arm):
    center = images[0]
    cost = image_costs(images)
    seed = paths(cost.mean(0), center).argmin(-1)
    v, f = [], []
    for i, s in enumerate(SIDES):
        side = images[i+1]
        reverse = pull(cost[i], s) if arm == "two" else stereo.pair_cost(side, center, -s)
        func = stereo.margins if arm in ("rays", "rays_open") else segments
        vi, fi = func(vertical(reverse, side), s)
        v.append(vi)
        f.append(fi)
    visible, front = np.stack(v), np.stack(f)
    a, h = stereo.price(cost, visible, front, "reverse")
    request = paths(stereo.states(a, h).min(0), center).argmin(-1)
    return D[license_move(seed, request, cost, visible, front, arm)]


def predict(images, camera, arm="main"):
    """Return disparity (px). camera is a dict containing f, b, cx, cy."""
    x = np.asarray(images, dtype=float)
    if arm not in ARMS or x.shape != (3, 56, 104) or not np.all((0 <= x) & (x <= 1)):
        raise ValueError("arm or images")
    if arm == "seed":
        return stereo.winner(image_costs(x).mean(0), x[0])
    if arm == "reverse":
        return stereo.predict(x, "reverse")
    if arm == "witness":
        return solver.solve(x, solver.Camera(**camera)).disparity
    return proposal(x, arm)
