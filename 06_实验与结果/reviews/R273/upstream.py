"""R273. Three rectified, equally exposed views -> metric Gaussian modes."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

D = np.arange(2., 14.1, .5)
SIGMA = .44
SIDES = (1, -1)  # left, right. u_s = u + s*d
ARMS = ("none", "box2", "tent2", "gauss1", "gauss2")


@dataclass(frozen=True)
class Camera:
    f: float = 96.
    b: float = .15
    cx: float = 51.5
    cy: float = 27.5


@dataclass
class Modes:
    disparity: np.ndarray
    sd: np.ndarray
    mass: np.ndarray


@dataclass
class Cloud:
    xyz: np.ndarray
    cov: np.ndarray
    mass: np.ndarray
    radiance: np.ndarray


def lift(modes, reference, cam):
    """Linearization of B (u-cx, v-cy, f)/d. XYZ in metres."""
    d = modes.disparity
    v, u = np.indices(reference.shape)
    rays = np.stack([u - cam.cx, v - cam.cy, np.full_like(u, cam.f, float)], -1)
    xyz = rays[:, :, None, :] * (cam.b / d)[..., None]
    factor = np.zeros(d.shape + (3, 3))
    factor[..., 0, 0] = factor[..., 1, 1] = cam.b * SIGMA / d
    factor[..., :, 2] = -xyz * (modes.sd / d)[..., None]
    cov = factor @ factor.swapaxes(-1, -2)
    return Cloud(xyz, cov, modes.mass, reference.copy())


def project(cloud, cam, s):
    """Project both metric means and metric covariance to (u_s, v, d)."""
    x, y, z = np.moveaxis(cloud.xyz, -1, 0)
    a = cam.f / z
    us, vs, d = (x + s * cam.b) * a, y * a, cam.b * a
    J = np.zeros_like(cloud.cov)
    J[..., 0, 0] = J[..., 1, 1] = a
    J[..., 0, 2] = -us / z
    J[..., 1, 2] = -vs / z
    J[..., 2, 2] = -d / z
    return us + cam.cx, vs + cam.cy, d, J @ cloud.cov @ J.swapaxes(-1, -2)


def image_costs(images):
    """Subpixel sampling, truncated intensity, bilateral spatial support."""
    center = images[0]
    h, w = center.shape
    v, u = np.indices(center.shape)
    planes = []
    for s, side in zip(SIDES, images[1:], strict=True):
        x = u[..., None] + s * D
        i = np.floor(x).astype(int)
        frac = x - i
        sample = ((1 - frac) * side[v[..., None], i.clip(0, w - 1)]
                  + frac * side[v[..., None], (i + 1).clip(0, w - 1)])
        raw = np.minimum(np.abs(sample - center[..., None]), .16)
        valid = (x >= 0) & (x <= w - 1)
        num, den = np.zeros_like(raw), np.zeros_like(raw)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                y1, x1 = (v + dy).clip(0, h - 1), (u + dx).clip(0, w - 1)
                delta = (center[y1, x1] - center) / .055
                weight = np.exp(-.5 * (dy**2 + dx**2 + delta**2))
                ww = weight[..., None] * valid[y1, x1]
                num += ww * raw[y1, x1]
                den += ww
        planes.append(np.where(valid, num / np.maximum(den, 1.e-10), .06))
    return np.stack(planes)


def paths(cost, ref):
    """Four directional passes, unit-label transitions and an edge-dependent cap."""
    total = np.zeros_like(cost)
    for axis in (0, 1):
        for direction in (1, -1):
            c = cost.swapaxes(0, axis)[::direction]
            guide = ref.swapaxes(0, axis)[::direction]
            dst = total.swapaxes(0, axis)[::direction]
            last = c[0]
            dst[0] += last
            for t in range(1, len(c)):
                cap = .012 + .043 * np.exp(-np.abs(guide[t] - guide[t-1]) / .05)
                q = last - last.min(-1, keepdims=True)
                step = np.minimum(q, cap[:, None])
                step[:, 1:] = np.minimum(step[:, 1:], q[:, :-1] + .008)
                step[:, :-1] = np.minimum(step[:, :-1], q[:, 1:] + .008)
                last = c[t] + step
                dst[t] += last
    return total * .25


def modes_from(cost, count, stress=False):
    """Fixed mode separation. Weights describe choices, not calibrated probabilities."""
    best = np.argmin(cost, -1)
    ids = best[..., None]
    if count == 2:
        other = np.where(np.abs(D - D[ids]) >= 1.5, cost, np.inf).argmin(-1)
        ids = np.stack([best, other], -1)
    score = np.take_along_axis(cost, ids, -1)
    mass = np.exp(-(score - score[..., :1]) / .010)
    mass /= mass.sum(-1, keepdims=True)
    # Local rms of the cost-based weights plus discrete sampling uncertainty.
    left, right = ids - 1, ids + 1
    w = np.zeros_like(score)
    for j in (left, right):
        val = np.take_along_axis(cost, j.clip(0, len(D)-1), -1)
        w += np.where((j >= 0) & (j < len(D)), np.exp((score - val) / .010), 0.)
    sd = np.sqrt((.5**2 / 12) + .5**2 * w / (1 + w))
    d = D[ids]
    if stress:
        stripe = (np.arange(cost.shape[1]) % 16) < 4
        d[:, stripe] = 8.
        sd[:, stripe] = .5 / np.sqrt(12.)
        mass[:, stripe] = 0.
        mass[:, stripe, 0] = 1.
    return Modes(d, sd, mass)


def tent(t):
    return np.maximum(1 - np.abs(t) / np.sqrt(6.), 0.)


def tent_cdf(t):
    tail = .5 * tent(t)**2
    return np.where(t < 0, tail, 1 - tail)


def features(state, cam, s):
    """d, projected disparity from the pixel, x width, regression slope, conditional sd."""
    if isinstance(state, Cloud):
        us, _, d, Q = project(state, cam, s)
        source = np.arange(us.shape[1])[None, :, None]
        q = s * (us - source)
        var = Q[..., 0, 0]
        gain = s * Q[..., 2, 0] / var
        cond = np.sqrt(Q[..., 2, 2] - Q[..., 2, 0]**2 / var)
    else:
        d = q = state.disparity
        var = SIGMA**2 + state.sd**2
        gain = state.sd**2 / var
        cond = SIGMA * state.sd / np.sqrt(var)
    return d, q, np.sqrt(var), gain, cond


def transmittance(state, cam, s, kernel):
    """Gather along rectified epipolar strips. Exclude the entire query column.

    A foreground competitor at (u-s*k,v+dy) projects near (u+s*d,v)
    if its disparity is close to k+d. Accumulate mutually exclusive
    alternatives *before* multiplying contributions from different rays.
    """
    d, q, width, gain, cond = features(state, cam, s)
    h, w = d.shape[:2]
    T = np.ones((h, w, len(D)))
    if kernel == "gauss":
        vert = np.exp(-.5 / SIGMA**2)
    elif kernel == "tent":
        vert = tent(1 / SIGMA)
    elif kernel == "box":
        vert = 0.
    else:
        raise ValueError(kernel)
    for k in range(1, min(14, w)):
        src, dst = (slice(None, -k), slice(k, None))
        if s < 0:
            src, dst = dst, src
        dx = k + D - q[:, src, :, None]
        ahead = d[:, src, :, None] - D - .75
        if kernel == "box":
            hit = np.maximum(1 - np.abs(dx), 0.) * (ahead > 0.)
        else:
            tx = dx / width[:, src, :, None]
            tz = (ahead + gain[:, src, :, None] * dx) / cond[:, src, :, None]
            if kernel == "gauss":
                hit = np.exp(-.5 * tx**2) * ndtr(tz)
            else:
                hit = tent(tx) * tent_cdf(tz)
        coverage = .95 * (state.mass[:, src, :, None] * hit).sum(axis=2)
        T[:, dst] *= 1 - coverage
        if vert > 0:
            T[1:, dst] *= 1 - vert * coverage[:-1]
            T[:-1, dst] *= 1 - vert * coverage[1:]
    return T


def reweight(cost, T):
    price = T * cost + (1 - T) * .018
    return .5 * (price[0] + price[1]) + .06 * (1 - T[0]) * (1 - T[1])


def reconstruct(images, cam=Camera(), arm="gauss2", stress=False, *, direct=False):
    """Only observations and camera enter. 'direct' is an equivalence check."""
    images = np.asarray(images, dtype=np.float64)
    if (images.shape != (3, 56, 104) or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 1):
        raise ValueError("expected three co-calibrated images")
    if arm not in ARMS or min(cam.f, cam.b) <= 0:
        raise ValueError("arm or camera")
    cost = image_costs(images)
    ref = images[0]
    initial = paths(cost.mean(0), ref)
    count = 1 if arm == "gauss1" else 2
    modes = modes_from(initial, count, stress)
    kernel = arm[:-1]
    for _ in range(2):
        if arm == "none":
            T = np.ones_like(cost)
        else:
            state = lift(modes, ref, cam) if kernel == "gauss" and not direct else modes
            T = np.stack([transmittance(state, cam, s, kernel) for s in SIDES])
        aggregate = paths(reweight(cost, T), ref)
        modes = modes_from(aggregate, count)
    best = aggregate.argmin(-1)
    # T is the evidence used to select this depth, not a post-hoc reprojection.
    selected = np.take_along_axis(T, best[None, ..., None], -1)[..., 0]
    return {
        "disparity": modes.disparity[..., 0].copy(),
        "seed": D[initial.argmin(-1)],
        "transmission": selected,
        "cloud": lift(modes, ref, cam),
    }
