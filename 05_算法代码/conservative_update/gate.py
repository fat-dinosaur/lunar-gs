"""One-sided clipping by candidate-independent photometric feasible intervals.

NumPy CPU, east/south, metres. The inclusion condition in derivation.md
is essential. An estimated envelope is not a calibrated confidence interval.
"""
from math import ceil, hypot, pi, sqrt

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

SEARCH = 6.
R = 1/16
CAP = 2.5


def _array(x):
    if hasattr(x, "detach"):
        if x.device.type != "cpu":
            raise ValueError("CPU only")
        x = x.detach().numpy()
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise ValueError("expected real numeric input")
    return a.astype(np.float64, copy=False)


def _folds(z, a, psf):
    # A bilinear patch has affine determinant for each constant slope.
    dx = np.diff(z, axis=1)
    dy = np.diff(z, axis=0)
    bad = np.zeros((len(z)-1, z.shape[1]-1), bool)
    gy, gx = np.gradient(z)
    det = []
    for ax, ay in a:
        low = 1+np.minimum(ax*dx[:-1], ax*dx[1:])+np.minimum(ay*dy[:, :-1], ay*dy[:, 1:])
        bad |= ~(low > 0)
        det.append(np.maximum(1+ax*gx+ay*gy, 1.e-12))
    mask = np.zeros(z.shape, bool)
    for j in (0, 1):
        for i in (0, 1):
            mask[j:j+len(bad), i:i+bad.shape[1]] |= bad
    radius = ceil(SEARCH*np.linalg.norm(a, axis=1).max()+2*psf)
    return maximum_filter(mask, size=2*radius+1, mode="constant", cval=1), det, np.hypot(gx, gy)


def _detector(im):
    valid = np.isfinite(im)
    img = np.where(valid, im, 0.)
    full = minimum_filter(valid, size=5, mode="constant", cval=0)
    hp = np.diff(np.diff(img, n=2, axis=0), n=2, axis=1)/6
    hp = hp[minimum_filter(valid, size=3)[1:-1, 1:-1]]
    sigma = np.median(abs(hp-np.median(hp)))/.67448975 if hp.size else np.inf
    # Tables indexed by the nearest lattice node, with x component first.
    tables = []
    for axis in (1, 0):
        first = abs(np.diff(img, axis=axis))
        second = abs(np.diff(img, n=2, axis=axis))
        edge = np.maximum(first[:, :-1], first[:, 1:]) if axis else np.maximum(first[:-1], first[1:])
        edge = np.pad(edge, ((0, 0), (1, 1)) if axis else ((1, 1), (0, 0)))
        second = np.pad(second, ((0, 0), (1, 1)) if axis else ((1, 1), (0, 0)))
        tables.extend([maximum_filter(edge, size=(3, 1) if axis else (1, 3)),
                       maximum_filter(second, size=3)])
    return sigma, (img, full, *tables)


def _bin(model, x, y, a, diff):
    im, valid, lx, mx, ly, my = model
    i = np.floor(x+.5).astype(int).clip(0, im.shape[1]-1)
    j = np.floor(y+.5).astype(int).clip(0, im.shape[0]-1)
    u = np.floor(x).astype(int).clip(0, im.shape[1]-2)
    v = np.floor(y).astype(int).clip(0, im.shape[0]-2)
    tx, ty = (x-u).clip(0., 1.), (y-v).clip(0., 1.)
    value = ((1-ty)*((1-tx)*im[v, u]+tx*im[v, u+1])
             + ty*((1-tx)*im[v+1, u]+tx*im[v+1, u+1]))
    ax, ay = R*abs(a)
    sx, sy = lx[j, i], ly[j, i]
    budget = ax*sx+ay*sy
    budget += .5*(mx[j, i]*np.minimum(.25, tx*(1-tx)+ax)
                  + my[j, i]*np.minimum(.25, ty*(1-ty)+ay))
    return value, budget, diff[0]*sx+diff[1]*sy, valid[j, i]


def feasible(images, residual_init_m, slopes, gsd_m=2., *, psf_px=.60):
    """Compute a hull without a candidate. NaN endpoints mean abstention.

    images [2,H,W] with mutually comparable brightness, init [H,W],
    constant slopes [2,2] in m/m, known common Gaussian PSF sigma in px.
    The +/-6 m search applies to corrections only. NaNs denote missing data.
    """
    z, data, s = map(_array, (residual_init_m, images, slopes))
    if (z.ndim != 2 or min(z.shape) < 5 or data.shape != (2, *z.shape)
            or s.shape != (2, 2) or not np.isfinite(s).all()
            or not np.isfinite(gsd_m) or gsd_m <= 0
            or not np.isfinite(psf_px) or not 0 <= psf_px <= 4
            or np.isinf(data).any() or np.isinf(z).any()):
        raise ValueError("expected finite camera, 2 images, matching init; NaN denotes a gap")
    a = s/gsd_m
    if not np.isfinite(a).all() or R*abs(a).max() > .5:
        raise ValueError("half bin traverses more than half a pixel")
    veto, det, grad = _folds(z, a, psf_px)
    (sd0, m0), (sd1, m1) = map(_detector, data)
    eps = 64*np.finfo(float).eps*max(1., abs(m0[0]).max(), abs(m1[0]).max())
    noise = 3*hypot(sd0, sd1)+eps
    diff = abs(a[1]-a[0])
    lo, hi = [np.full(z.shape, np.nan) for _ in range(2)]
    support = np.zeros(z.shape, bool)
    y, x = np.nonzero(~veto & np.isfinite(z) & bool(diff.any()))
    # At most 96 * 512 ray samples per view per chunk. Boxes overlap at endpoints.
    left = np.arange(-SEARCH, SEARCH, 2*R)[:, None]
    for start in range(0, len(y), 512):
        j, i = y[start:start+512], x[start:start+512]
        heights = z[j, i]+(left+R)
        b0, e0, g0, v0 = _bin(m0, i+a[0, 0]*heights, j+a[0, 1]*heights, a[0], diff)
        b1, e1, g1, v1 = _bin(m1, i+a[1, 0]*heights, j+a[1, 1]*heights, a[1], diff)
        psf = (psf_px*sqrt(2/pi)*grad[j, i])*np.maximum(g0/det[1][j, i], g1/det[0][j, i])
        ok = (v0 & v1).all(axis=0)
        support[j, i] = ok
        plausible = abs(b0-b1) <= noise+e0+e1+psf
        found = ok & plausible.any(axis=0)
        lo[j, i] = np.where(found, (plausible.argmax(axis=0)*2*R)-SEARCH, np.nan)
        hi[j, i] = np.where(found, SEARCH-plausible[::-1].argmax(axis=0)*2*R, np.nan)
    return dict(lower_m=lo, upper_m=hi, support=support, veto=veto,
                sigma=np.array([sd0, sd1]), init_m=z.copy())


def restrict(interval, candidate_m):
    """Restrict a proposed absolute height in the same residual reference frame."""
    z = interval["init_m"]
    c = _array(candidate_m)
    if c.shape != z.shape:
        raise ValueError("candidate must match init")
    lower, upper = interval["lower_m"], interval["upper_m"]
    d = np.where(np.isfinite(c), c-z, 0.).clip(-CAP, CAP)
    step = np.where((lower > 0) & (d > 0), np.minimum(lower, d),
                    np.where((upper < 0) & (d < 0), np.maximum(upper, d), 0.))
    moved = step != 0
    full = moved & (step == d) & (abs(c-z) <= CAP)
    return dict(interval, residual_m=z+step, delta_m=step,
                accepted=full, shrunk=moved & ~full, kept=~moved)


def conservative_update(images, residual_init_m, candidate_m, slopes, gsd_m=2., *, psf_px=.60):
    """One call, CPU only. Returns NumPy arrays. Input candidate_m is not a delta."""
    return restrict(feasible(images, residual_init_m, slopes, gsd_m, psf_px=psf_px), candidate_m)
