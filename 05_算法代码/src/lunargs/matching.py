"""Robust variational stereo for small, co-centred orthographic image stacks.

Only images and calibration enter the estimator. See matching/README.md for
the sampling convention, optimisation and limits of the confidence score.
"""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter, minimum_filter1d


def _empty(shape):
    return dict(height_m=np.full(shape, np.nan), confidence=np.zeros(shape),
                valid=np.zeros(shape, bool), saturated=np.zeros(shape, bool))


def _normalise(frame):
    """Robust per-frame offset/scale, noise estimate and isolated spike repair."""
    finite = np.isfinite(frame)
    samples = frame[finite]
    if not samples.size:
        return None
    centre = np.median(samples)
    scale = np.median(np.abs(samples - centre)) / 0.67449
    if not scale > 0:
        return None
    f = (frame - centre) / scale
    # Separable second differences attenuate smooth signal. For iid noise
    # the 3x3 stencil has L2 norm 6. Ignore stencils intersecting nodata.
    detail = np.diff(np.diff(f, n=2, axis=0), n=2, axis=1)
    detail = detail[np.isfinite(detail)]
    if not detail.size:
        return None
    noise = np.median(np.abs(detail)) / (6 * 0.67449)
    if noise >= 0.95:
        return None
    f = np.where(finite, f, 0.0)
    local = median_filter(f, size=3)
    f = np.where(np.abs(f - local) > max(2.5, 7 * noise), local, f)
    return gaussian_filter1d(f, 0.55, axis=0, radius=2), max(noise, 0.05)


def _support(frame, u_min, u_max):
    """Every horizontal interpolation tap must exist throughout the search."""
    w = frame.shape[1]
    left, right = np.floor(u_min).astype(int)-2, np.floor(u_max).astype(int)+3
    finite = minimum_filter1d(np.isfinite(frame), 5, axis=0)
    counts = np.pad(np.cumsum(~finite, axis=1), ((0, 0), (1, 0)))
    missing = counts[:, (right+1).clip(0, w)] - counts[:, left.clip(0, w)]
    return (left >= 0) & (right < w) & (missing == 0)


def _resample(frame, u):
    """Gaussian reconstruction along image rows. u has shape (levels, W)."""
    base = np.floor(u).astype(int)
    total = np.zeros_like(u)
    sampled = np.zeros((len(u), u.shape[1], frame.shape[0]))
    for shift in range(-2, 4):
        col = base + shift
        k = np.exp(-0.5 * ((col-u) / 0.70)**2)
        sampled += frame.T[col.clip(0, frame.shape[1]-1)] * k[..., None]
        total += k
    return (sampled / total[..., None]).transpose(0, 2, 1)


def _cost(data, angles, levels, offsets=(-0.25, 0.25)):
    """Return the label costs, common full-range support and effective angles.

    Both camera projection and regularisation use heights in units of GSD.
    Buffer one slab of labels so the working set does not scale as V*D*H*W.
    """
    _, h, w = data.shape
    cx = (w-1) / 2
    x = np.arange(w) - cx
    cameras, noises = [], []
    use = np.ones((h, w), bool)
    for frame, angle in zip(data, angles):
        result = _normalise(frame)
        if result is None:
            continue
        f, noise = result
        c, s = np.cos(angle), np.sin(angle)
        base = cx + x*c
        bounds = -levels[[0, -1]]*s
        use &= _support(frame, base + min(offsets)*c + bounds.min(),
                        base + max(offsets)*c + bounds.max())
        cameras.append((f, base, c, s))
        noises.append(noise)
    if len(cameras) < 2 or not use.any():
        return None
    tangents = np.array([s/c for _, _, c, s in cameras])
    leverage = np.sum((tangents - tangents.mean())**2)
    if leverage < 1.e-12:
        return None
    # Typical noise standard deviation after the two smoothing kernels.
    sigma = 0.48 * np.median(noises)
    volume = np.zeros((len(levels), h, w))
    chunk = max(1, 1_000_000 // (len(cameras)*h*w))
    for start in range(0, len(levels), chunk):
        part = slice(start, start+chunk)
        z = levels[part, None]
        for dx in offsets:
            views = np.stack([_resample(f, base + dx*c - z*s)
                              for f, base, c, s in cameras]) / sigma
            if len(views) == 2:
                centre = views.mean(axis=0)
            else:
                # One robust location update, starting at the median.
                r = (views - np.median(views, axis=0)) / 2
                wt = 1 / np.sqrt(1 + r*r)
                centre = (wt*views).sum(axis=0) / wt.sum(axis=0)
            # Pseudo-Huber residual, not a probabilistic log likelihood.
            volume[part] += (4 / len(offsets)) * (
                np.sqrt(1 + ((views-centre)/2)**2) - 1).sum(axis=0)
    use &= np.ptp(volume, axis=0) > 1.e-10
    if not use.any():
        return None
    volume[:, ~use] = 0
    return volume, use, leverage, len(cameras)


def _minimum(cost, levels):
    """Sub-label quadratic correction at an interior, discrete minimum."""
    k = cost.argmin(axis=0)
    middle = (k > 0) & (k < len(levels)-1)
    i = np.where(middle, k, 1)
    y, x = np.ogrid[:k.shape[0], :k.shape[1]]
    left, mid, right = cost[i-1, y, x], cost[i, y, x], cost[i+1, y, x]
    curvature = left + right - 2*mid
    shift = np.divide(0.5*(left-right), curvature, out=np.zeros_like(mid),
                      where=middle & (curvature > 1.e-14))
    return levels[k] + (levels[1]-levels[0])*shift.clip(-0.5, 0.5)


def _slope_correction(z):
    """D^T (1 - w) D z for robust first differences on horizontal/vertical edges."""
    rhs = np.zeros_like(z)
    for a, b in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]:
        diff = z[b] - z[a]
        corr = diff * (1 - 1/np.sqrt(1 + (diff/0.12)**2))
        rhs[a] -= corr
        rhs[b] += corr
    return rhs


def _solve(cost, use, levels, slope, bending):
    """Half-quadratic splitting with one majorisation step per penalty."""
    averaged = gaussian_filter(cost, (0, 1.5, 1.5))
    weight = gaussian_filter(use.astype(float), 1.5)
    averaged /= np.maximum(weight, 1.e-10)
    initial = _minimum(averaged, levels)
    z = np.where(weight > 1.e-3, initial, np.median(initial[use]))
    # Neumann graph Laplacian is diagonal in a type-II cosine basis.
    h, w = use.shape
    ly = 2 - 2*np.cos(np.pi*np.arange(h)/h)
    lx = 2 - 2*np.cos(np.pi*np.arange(w)/w)
    lap = ly[:, None] + lx
    reg = slope*lap + bending*lap**2
    for beta in np.geomspace(0.03, 12, 18):
        objective = cost + 0.5*beta*(levels[:, None, None] - z)**2
        q = np.where(use, _minimum(objective, levels), z)
        rhs = beta*q + slope*_slope_correction(z)
        z = idctn(dctn(rhs, norm="ortho") / (beta+reg), norm="ortho")
        z = z.clip(levels[0], levels[-1])
    return z, initial, averaged


def _reconstruct(prepared, levels, gsd, slope, bending):
    cost, use, leverage, n = prepared
    z, local, avg = _solve(cost, use, levels, slope, bending)
    # The gap to any competing *data* hypothesis one grid pitch away.
    # The prior must not turn a flat local profile into a confident match.
    best = avg.min(axis=0)
    sep = min(1.0, 0.4*(levels[-1]-levels[0]))
    far = np.abs(levels[:, None, None]-local) >= sep
    gap = np.maximum(np.where(far, avg, np.inf).min(axis=0) - best, 0)
    score = ((gap / (gap+0.1)) * (leverage / (leverage+0.04))
             / (1+np.abs(z-local)) / (1+best/n))
    saturated = (np.minimum(z-levels[0], levels[-1]-z) <= 0.5*(levels[1]-levels[0]))
    return dict(height_m=np.where(use, z*gsd, np.nan), valid=use.copy(),
                confidence=np.where(use & ~saturated, score, 0.0),
                saturated=use & saturated)


def estimate(images, angles_deg, gsd_m, *, min_m=-3.0, max_m=3.0, step_m=0.1):
    """Estimate terrain height (m) on the common orthographic map.

    images[V,H,W] are grayscale samples with optional NaN gaps. Every view
    uses u = (x cos(a) - z sin(a))/gsd + (W-1)/2, v = row. Positive z is up.
    The search interval must span a whole number of at least two increments.
    Returns HxW height_m (NaN if invalid), valid, saturated (within half a
    step of a bound) and confidence (0..1, high is better, uncalibrated).
    """
    if any(np.ma.isMaskedArray(a) or np.asarray(a).dtype.kind not in "iuf"
           for a in (images, angles_deg, gsd_m, min_m, max_m, step_m)):
        raise ValueError("use real numeric inputs and NaN for missing samples")
    data = np.asarray(images, dtype=float)
    angles = np.asarray(angles_deg, dtype=float)
    if data.ndim != 3 or data.shape[0] < 2 or min(data.shape[1:]) < 3:
        raise ValueError("expected a [V,H,W] image stack with at least two views")
    if angles.shape != (len(data),) or not np.all(np.abs(angles) < 90):
        raise ValueError("each image needs a signed angle strictly inside (-90,90)")
    params = np.asarray((gsd_m, min_m, max_m, step_m), dtype=float)
    if (params.shape != (4,) or not np.isfinite(params).all() or gsd_m <= 0
            or min_m >= max_m or step_m <= 0 or np.isinf(data).any()):
        raise ValueError("invalid sampling geometry, search bounds or infinite data")
    count = (max_m-min_m)/step_m
    if count < 2-1.e-10 or not np.isclose(round(count), count, rtol=0, atol=1.e-9):
        raise ValueError("search range must contain at least two whole steps")
    levels = np.linspace(min_m, max_m, round(count)+1)/gsd_m
    prepared = _cost(data, np.deg2rad(angles), levels)
    if prepared is None:
        return _empty(data.shape[1:])
    return _reconstruct(prepared, levels, gsd_m, 2.0, 2.0)
