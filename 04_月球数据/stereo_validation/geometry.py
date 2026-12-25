"""Pinhole test on each pair and direction in isolation. No learned model."""
from dataclasses import dataclass, replace
import numpy as np


@dataclass
class Frame:
    K: np.ndarray
    T: np.ndarray  # camera to world
    d: np.ndarray  # original positive EXR samples, others NaN
    step: np.ndarray  # local spacing toward +infinity
    below: np.ndarray  # local spacing toward -infinity
    clip: float  # own 98th percentile


def make_frame(K, T, d, dtype=np.float16):
    K, T, d = [np.asarray(x, dtype=np.float64) for x in (K, T, d)]
    if not (K.shape == (3, 3) and T.shape == (4, 4) and d.ndim == 2
            and np.isfinite(K).all() and np.isfinite(T).all()
            and K[0, 0] > 0 and K[1, 1] > 0 and K[0, 1] == K[1, 0] == 0
            and np.array_equal(K[2], [0, 0, 1]) and np.array_equal(T[3], [0, 0, 0, 1])):
        raise ValueError("invalid matrices")
    R = T[:3, :3]
    if np.linalg.det(R) <= 0 or np.linalg.norm(R.T@R - np.eye(3)) > 1e-5:
        raise ValueError("rotation is not proper")
    d = np.where(np.isfinite(d) & (d > 0), d, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        q = d.astype(dtype)
        if not np.array_equal(d, q, equal_nan=True):
            raise ValueError("incompatible EXR precision")
        hi = np.nextafter(q, dtype(np.inf)).astype(float) - d
        lo = d - np.nextafter(q, dtype(-np.inf)).astype(float)
    # At maximum finite HALF, extend the last finite spacing only for the stress test.
    hi = np.where(np.isposinf(hi), lo, hi)
    finite = d[np.isfinite(d)]
    return Frame(K, T, d, hi, lo, float(np.percentile(finite, 98)) if finite.size else np.nan)


def perturb(a, sign):
    half = (a.step if sign > 0 else a.below) / 2
    return replace(a, d=a.d + sign*half)


def rays(a, uv, s, kind):
    q = np.column_stack((uv+s, np.ones(len(uv)))) @ np.linalg.inv(a.K).T
    if kind == "D":
        q /= np.linalg.norm(q, axis=1, keepdims=True)
    elif kind != "Z":
        raise ValueError("unknown depth convention")
    return q


def project(b, points, s):
    p = points @ b.K.T
    return p[:, :2] / np.where(p[:, 2:] > 0, p[:, 2:], 1.) - s


def transport(a, b, p, sign):
    R = np.linalg.solve(b.T[:3, :3], a.T[:3, :3])
    t = np.linalg.solve(b.T[:3, :3], a.T[:3, 3] - b.T[:3, 3])
    return p @ R.T + sign*t


def margin(a, uv):
    return np.minimum(uv, np.array(a.d.shape[::-1])-1-uv).min(axis=1)


def sample(a, uv):
    # Clamping protects reads only. The bounds test rejects incomplete support.
    h, w = a.d.shape
    ok = ((uv >= 0) & (uv < [w-1, h-1])).all(axis=1)
    x, y = np.where(ok[:, None], uv, 0.).T
    u, v = x.astype(int), y.astype(int)
    dx, dy = x-u, y-v
    grid = a.d[v[:, None]+[0, 0, 1, 1], u[:, None]+[0, 1, 0, 1]]
    ok &= np.isfinite(grid).all(axis=1)
    weights = np.column_stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy))
    value = np.where(ok, np.sum(grid*weights, axis=1), 1.)
    return ok, value, np.ptp(grid, axis=1)/value, (grid <= a.clip).all(axis=1)


@dataclass
class Pass:
    valid: np.ndarray
    error: np.ndarray
    back: np.ndarray
    margin: np.ndarray
    spread: np.ndarray
    clip: np.ndarray
    relative: np.ndarray
    axial: np.ndarray


def forward(a, b, uv, kind, offset, sign=1):
    d = a.d[uv[:, 1], uv[:, 0]]
    valid = np.isfinite(d)
    p = rays(a, uv, offset, kind) * np.where(valid, d, 1.)[:, None]
    in_b = transport(a, b, p, sign)
    xy = project(b, in_b, offset)
    ok, observed, spread, clip = sample(b, xy)
    prediction = in_b[:, 2] if kind == "Z" else np.linalg.norm(in_b, axis=1)
    delta = prediction - observed
    back = transport(b, a, rays(b, xy, offset, kind)*observed[:, None], sign)
    error = np.linalg.norm(project(a, back, offset) - uv, axis=1)
    valid &= ok & (in_b[:, 2] > 0) & (back[:, 2] > 0)
    valid &= np.isfinite(delta) & np.isfinite(error)
    # Post hoc diagnostic. Express both kinds of depth error on the target optical axis.
    factor = in_b[:, 2]/np.where(prediction > 0, prediction, 1.)
    return Pass(valid, delta, error, margin(b, xy), spread, clip, delta/observed, delta*factor)


def intersect(runs):
    return np.logical_and.reduce([v.valid for v in runs.values()])


def med(a):
    return float(np.median(a)) if a.size else None


def summary(t, mask):
    if not mask.any():
        return None
    e = t.error[mask]
    m, p95 = np.percentile(np.abs(e), [50, 95])
    px, q95 = np.percentile(t.back[mask], [50, 95])
    return dict(abs_m=float(m), p95_m=float(p95), signed_m=med(e),
                roundtrip_px=float(px), p95_px=float(q95))


def compact(runs, mask):
    return {"n": int(mask.sum()),
            **{k: med(np.abs(r.error[mask])) for k, r in runs.items()}}


CASES = {"Z05": ("Z", .5), "Z0": ("Z", 0.), "D05": ("D", .5), "D0": ("D", 0.)}


def evaluate(a, b):
    yy, xx = np.mgrid[2:a.d.shape[0]:4, 2:a.d.shape[1]:4]
    uv = np.column_stack((xx.ravel(), yy.ravel()))
    x, y = uv.T
    primary = {k: forward(a, b, uv, *arg) for k, arg in CASES.items()}
    support = intersect(primary)
    out = dict(n=len(uv), source_invalid=int(np.isnan(a.d[y, x]).sum()),
               own={k: int(v.valid.sum()) for k, v in primary.items()},
               common=int(support.sum()), main={k: summary(v, support) for k, v in primary.items()})

    # Common censoring across all four hypotheses. Only the occlusion flag depends on Z05.
    m = np.minimum.reduce([margin(a, uv)] + [p.margin for p in primary.values()])
    grid = np.stack([a.d[y+j, x+i] for j in (-1, 0, 1) for i in (-1, 0, 1)])
    e = np.maximum.reduce([np.ptp(grid, axis=0)/a.d[y, x]] + [p.spread for p in primary.values()])
    clipped = np.logical_and.reduce([a.d[y, x] <= a.clip] + [p.clip for p in primary.values()])
    ref = primary["Z05"]
    behind = support & (ref.relative > .01)
    ahead = support & (ref.relative < -.01)
    out.update(behind=int(behind.sum()), ahead=int(ahead.sum()),
               z05_ulp=med(np.abs(ref.error[support])/a.step[y, x][support]))
    sensitivity = {"posthoc_axial": {
        "n": int(support.sum()), **{k: med(np.abs(v.axial[support])) for k, v in primary.items()}}}
    for key, keep in (("edge8", m >= 8), ("edge32", m >= 32), ("relief1", e <= .01),
                      ("relief3", e <= .03), ("p98", clipped), ("visible_proxy", ~behind)):
        sensitivity[key] = compact(primary, support & keep)
    shifted = {**primary, "Zm05": forward(a, b, uv, "Z", -.5),
               "Z025": forward(a, b, uv, "Z", .25), "Z075": forward(a, b, uv, "Z", .75),
               "Z1": forward(a, b, uv, "Z", 1.)}
    sensitivity["centers"] = compact(shifted, intersect(shifted))
    reverse = {"Z05": ref, "reversed": forward(a, b, uv, "Z", .5, sign=-1)}
    sensitivity["negative"] = compact(reverse, support & intersect(reverse))
    # Use both opposite-sign combinations. Changing direction permutes the two rows.
    stress = {}
    for label, sign in (("up", 1), ("down", -1)):
        ap, bp = perturb(a, sign), perturb(b, -sign)
        stress[label] = {k: forward(ap, bp, uv, *arg) for k, arg in CASES.items()}
    same = support & intersect(stress["up"]) & intersect(stress["down"])
    for label, runs in {"base": primary, **stress}.items():
        sensitivity["half_"+label] = compact(runs, same)
    return {**out, "sensitivity": sensitivity}
