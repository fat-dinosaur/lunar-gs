"""Postprocess a frozen orthorectified stereo pair. Pure NumPy and SciPy."""
import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter, uniform_filter

__all__ = ["refine"]


def _real(a):
    v = np.asarray(a)
    if v.dtype.kind not in "iuf" or np.ma.isMaskedArray(a) or np.isinf(v).any():
        raise ValueError("use real arrays, NaN for missing")
    return v.astype(np.float64, copy=False)


def _huber(residual, floor):
    scale = 1.4826*np.median(abs(residual-np.median(residual)))
    return np.minimum(1., (1.5*max(floor, scale))/np.maximum(abs(residual), 1.e-14))


def _box(a, width):
    return uniform_filter(a, size=width, mode="constant", cval=0.)


def _plane(z, valid, x, y):
    """Three simultaneous local plane fits; no access to the optical proposals."""
    clean = np.where(valid, z, 0.)
    w = valid.astype(float)
    count = 49*_box(w, 7)
    if not valid.any():
        return clean, valid.copy()
    for iteration in range(3):
        mass = np.maximum(_box(w, 7), 1.e-12)

        def mean(a):
            return _box(w*a, 7)/mass

        mx, my, mz = mean(x), mean(y), mean(clean)
        xx, yy, xy = mean(x*x)-mx*mx, mean(y*y)-my*my, mean(x*y)-mx*my
        xz, yz = mean(x*clean)-mx*mz, mean(y*clean)-my*mz
        det = xx*yy-xy*xy
        good = valid & (count > 11.5) & (det > 1.e-8)
        den = np.where(good, det, 1.)
        fit = mz+((yy*xz-xy*yz)*(x-mx)+(xx*yz-xy*xz)*(y-my))/den
        fit = np.where(good, fit, clean)
        if iteration < 2:
            w[valid] = _huber((clean-fit)[valid], .05)
    return fit, good


def _sample(image, u, v, axis, parity):
    # axis is the x,y component index. Each parity has its own native samples.
    a = image[:, parity::2] if axis == 0 else image[parity::2, :]
    finite = np.isfinite(a)
    if finite.sum() < 16:
        return None
    low, mid, high = np.percentile(a[finite], (10, 50, 90))
    if high-low <= 1.e-12*max(1., abs(mid)):
        return None
    normalized = np.where(finite, (a-mid)/(high-low), 0.)
    dx, dy = (2., 1.) if axis == 0 else (1., 2.)
    gy, gx = np.gradient(normalized, dy, dx)
    if axis == 0:
        u = (u-parity)*.5
    else:
        v = (v-parity)*.5
    # Each of four taps needs its centered-difference neighbors.
    height, width = a.shape
    ok = (u >= 1) & (u < width-2) & (v >= 1) & (v < height-2)
    grid = (np.where(ok, v, 0.), np.where(ok, u, 0.))
    good = minimum_filter(finite, size=3, mode="constant", cval=0)
    i, j = grid[0].astype(int), grid[1].astype(int)
    ok &= good[i, j] & good[i+1, j] & good[i, j+1] & good[i+1, j+1]

    def pull(source):
        return map_coordinates(source, grid, order=1, prefilter=False, mode="constant")

    return pull(normalized), pull(gx), pull(gy), ok


def _nuisance(r, mean, gx, gy, x, y, valid):
    k = np.flatnonzero(valid)
    n = k.size
    # First-order model: local bias + gain + two components of sensor drift.
    f = [np.ones(n), mean.flat[k], gx.flat[k], gy.flat[k]]
    xx, yy = x.flat[k], y.flat[k]
    cols = f+[a*b for a in (xx, yy, yy*yy) for b in f]
    design = np.column_stack(cols)
    design /= np.maximum(np.sqrt(np.mean(design**2, axis=0)), 1.e-12)
    w = np.ones(n)
    response = r.flat[k]
    ridge = (1.e-8*n)*np.eye(design.shape[1])
    for step in range(3):
        gram = design.T@(w[:, None]*design)
        beta = np.linalg.solve(gram+ridge, design.T@(w*response))
        residual = response-design@beta
        w = _huber(residual, .01)
    error = np.zeros_like(r)
    weights = np.zeros_like(r)
    error.flat[k] = residual
    weights.flat[k] = w
    return error, weights


def _moments(pair, valid, x, y, baseline):
    first, second = pair
    m, gx, gy = [.5*(first[i]+second[i]) for i in range(3)]
    j = gx*baseline[..., 0]+gy*baseline[..., 1]
    r, w = _nuisance(first[0]-second[0], m, gx, gy, x, y, valid)
    mass = _box(w, 11)
    den = np.maximum(mass, 1.e-12)

    def avg(v):
        return _box(w*v, 11)/den

    m0, j0, r0 = avg(m), avg(j), avg(r)
    mm = np.maximum(avg(m*m)-m0*m0, 1.e-12)
    jm = avg(j*m)-j0*m0
    rm = avg(r*m)-r0*m0
    # Partial out the intercept and gray level jointly from j and r.
    a = np.maximum(avg(j*j)-j0*j0-jm*jm/mm, 0.)
    b = -(avg(j*r)-j0*r0-jm*rm/mm)
    c = np.maximum(avg(r*r)-r0*r0-rm*rm/mm, 0.)
    ok = valid & (mass >= .5) & (a > 1.e-14)
    b = np.where(ok, b, 0.)
    u = np.clip(b/(a+(.01/2.5)**2), -2.5, 2.5)
    rest = np.maximum(c-b*b/np.maximum(a, 1.e-14), 0.)
    se = np.sqrt(a*(rest+.01**2)/np.maximum(mass*121/9, 1.))
    return u, a, b, se, ok


def _transfer(u, other):
    _, a, b, se, _ = other
    predicted = a*u*u
    gain = 2*b*u-predicted-2*abs(u)*se
    reliability = np.clip(gain/np.maximum(predicted, 1.e-18), 0., 1.)
    return reliability, gain


def _evidence(images, z, slopes, valid, x, y, gsd):
    # Compute q without access to gs or inverse maps.
    field = slopes/gsd
    delta = field[0]-field[1]
    axis = int(np.argmin(np.mean(abs(delta), axis=(0, 1))))
    zero = np.zeros_like(x)
    off = np.zeros_like(valid)
    empty = dict(limit_m=zero, eligible=off, support=off.copy(),
                 gain_01=zero.copy(), gain_10=zero.copy(), split="xy"[axis])
    if not valid.any():
        return empty
    domain = valid.copy()
    folds = [[], []]
    for i in range(2):
        u = x+field[i, ..., 0]*z
        v = y+field[i, ..., 1]*z
        uy, ux = np.gradient(u)
        vy, vx = np.gradient(v)
        domain &= ux*vy-uy*vx > 0.
        for p in (0, 1):
            sample = _sample(images[i], u, v, axis, p)
            if sample is None:
                return empty
            domain &= sample[-1]
            folds[p].append(sample)
    if domain.sum() < 64:
        return empty
    xn, yn = 2*x/(x.shape[1]-1)-1, 2*y/(x.shape[0]-1)-1
    f, g = [_moments(pair, domain, xn, yn, delta) for pair in folds]
    w1, g1 = _transfer(f[0], g)
    w2, g2 = _transfer(g[0], f)
    eligible = f[4] & g[4] & (np.linalg.norm(delta, axis=-1) > 1.e-12)
    shared = eligible & (f[0]*g[0] > 0.)
    step = np.minimum(abs(f[0]), abs(g[0]))*np.minimum(w1, w2)
    limit = np.where(shared, np.sign(f[0])*step, 0.)
    return dict(limit_m=limit, eligible=eligible, support=domain,
                gain_01=g1, gain_10=g2, split="xy"[axis])


def refine(images, plane_m, stereo_m, prior_m, gs_m, inverse_m, slopes, *, gsd_m=1.5):
    """Absolute input and output heights in metres, slopes ordered (column,row).

    All three estimates preserve the prior's finite support. No masks or
    labels are accepted. The evidence in diagnostics is not a certificate.
    """
    im, plane, stereo, prior, gs, inv, s = map(
        _real, (images, plane_m, stereo_m, prior_m, gs_m, inverse_m, slopes))
    shape = prior.shape
    if (prior.ndim != 2 or min(shape) < 12 or im.shape != (2, *shape)
            or any(a.shape != shape for a in (plane, stereo, gs, inv))
            or s.shape not in ((2, 2), (2, *shape, 2))
            or not np.isscalar(gsd_m) or not np.isfinite(gsd_m) or gsd_m <= 0):
        raise ValueError("incompatible grids, slopes or pixel spacing")
    if s.ndim == 2:
        s = np.broadcast_to(s[:, None, None, :], (2, *shape, 2))
    y, x = np.indices(shape, dtype=float)
    ok = np.isfinite(prior) & np.isfinite(plane) & np.isfinite(stereo)
    source = np.where(ok, stereo-plane, 0.)
    fit, have = _plane(source, ok, x, y)
    traditional = np.where(have, stereo+np.clip(fit-source, -2.5, 2.5), prior)
    geom = ok & np.isfinite(s).all(axis=(0, 3))
    z = np.where(geom, prior-plane, np.nan)
    diag = _evidence(im, z, np.where(np.isfinite(s), s, 0.), geom, x, y, float(gsd_m))
    q = diag["limit_m"]

    def apply(candidate):
        d = np.where(np.isfinite(candidate), candidate-prior, 0.)
        return prior+np.clip(d, np.minimum(0., q), np.maximum(0., q))

    p_gs, p_inv = apply(gs), apply(inv)
    direct = np.where(ok & (q != 0.), np.clip(prior+q, stereo-2.5, stereo+2.5), prior)
    diag.update(p_direct=direct, plane_support=have, gs_step_m=p_gs-prior,
                inverse_step_m=p_inv-prior)
    return dict(p_gs=p_gs, p_inverse=p_inv, traditional=traditional, diagnostics=diag)
