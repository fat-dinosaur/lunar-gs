"""No-training plane sweep in the first pinhole camera's optical Z, in metres."""
import numpy as np


def normalize(patches, min_std):
    """Input [patch, sample, light]. One zero-mean unit vector per patch/light."""
    centered = patches - patches.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    valid = norm >= min_std * np.sqrt(patches.shape[1])
    return centered / np.maximum(norm[:, None, :], 1e-12), valid


def select(scores, rho, policy):
    """Keep all planned rows. Reject unsupported, ambiguous and boundary fits."""
    rows = np.arange(len(scores))
    peak = scores.argmax(axis=1)
    best = scores[rows, peak]
    available = np.isfinite(best)
    raw = np.where(available, 1 / rho[peak], np.nan)
    inside = (peak > 0) & (peak < len(rho) - 1)
    lo = scores[rows, np.maximum(peak - 1, 0)]
    hi = scores[rows, np.minimum(peak + 1, len(rho) - 1)]
    usable = available & inside & np.isfinite(lo) & np.isfinite(hi)
    contrast = usable & (best >= policy["minimum_zncc"])
    far = np.abs(peak[:, None] - np.arange(len(rho))) > policy["excluded_peak_radius"]
    runner = np.where(far, scores, -np.inf).max(axis=1)
    accept = contrast & np.isfinite(runner) & (best >= runner + policy["minimum_gap"])
    z = np.full(len(scores), np.nan)
    i = np.flatnonzero(accept)
    curvature = lo[i] + hi[i] - 2 * best[i]
    good = curvature < -1e-12
    j = i[good]
    delta = 0.5 * (lo[j] - hi[j]) / curvature[good]
    z[j] = 1 / (rho[peak[j]] + (rho[1] - rho[0]) * delta)
    counts = dict(zip(("attempted", "textured", "interior", "correlated", "unique",
                       "accepted"), (len(scores), available.sum(), usable.sum(),
                                     contrast.sum(), accept.sum(), len(j))))
    return raw, z, counts


def sweep(cameras, photos, policy, radius_m, keys):
    """Only images, poses and fixed settings enter this estimator, never the EXRs."""
    import cv2
    left, right = photos
    a, b = cameras
    h, w = left.shape[:2]
    stride, p = policy["stride_px"], policy["patch_radius_px"]
    rows, cols = np.mgrid[stride//2:h:stride, stride//2:w:stride]
    uv = np.column_stack((cols.ravel(), rows.ravel()))
    dy, dx = np.mgrid[-p:p+1, -p:p+1]
    xy = uv[:, None] + np.column_stack((dx.ravel(), dy.ravel()))
    if np.any((xy < 0) | (xy >= [w, h])):
        raise ValueError("reference patch outside the image")
    alt = np.linalg.norm(a.C) - radius_m
    if alt <= 0:
        raise ValueError("invalid nominal camera altitude")
    rho = np.linspace(1 / (alt * policy["far_multiple"]),
                      1 / (alt * policy["near_multiple"]), policy["levels"])
    # (R_a q + rho (C_a - C_b)) in camera b. Ratios cancel the factor rho.
    rays = a.directions(xy) @ b.R
    shift = (a.C - b.C) @ b.R
    ref, ok = normalize(left[xy[..., 1], xy[..., 0]], policy["minimum_std_dn"])
    volume = {key: np.full((len(uv), len(rho)), -np.inf) for key in keys}
    for k, inv_z in enumerate(rho):
        direction = rays + inv_z * shift
        z = direction[..., 2:]
        src = direction[..., :2] / np.where(z > 0, z, 1)
        src = src * b.K.diagonal()[:2] + b.K[:2, 2] - 0.5
        inside = ((z > 0) & (src >= 0) & (src <= [w-1, h-1])).all(axis=(1, 2))
        patches = cv2.remap(right, src.astype(np.float32), None, cv2.INTER_LINEAR)
        other, valid = normalize(patches, policy["minimum_std_dn"])
        for key in keys:
            i, j = map("ABC".index, key)
            score = np.einsum("ij,ij->i", ref[..., i], other[..., j])
            volume[key][:, k] = np.where(inside & ok[:, i] & valid[:, j], score, -np.inf)
    raw, screened, stages = {}, {}, {}
    for key in keys:
        raw[key], screened[key], stages[key] = select(volume[key], rho, policy)
    return uv, raw, screened, dict(bounds_z_m=[1/rho[-1], 1/rho[0]], counts=stages)
