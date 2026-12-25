"""Illumination ratios on a differentiable, single-surface Gaussian splat.

Coordinates and angle signs follow lunargs.matching. The estimator sees
only calibrated image stacks, metric scale, views and lighting vectors.
"""
from numbers import Real

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.optimize import minimize

from . import matching


_STRENGTH = 0.25
_NOISE = 0.015
_SIGMA = 0.72  # Effective footprint in sensor pixels including integration


def _slope(z):
    """Central differences with replicated end values. Return x then y."""
    x = np.pad(z, ((0, 0), (1, 1)), mode="edge")
    y = np.pad(z, ((1, 1), (0, 0)), mode="edge")
    return 0.5*(x[:, 2:] - x[:, :-2]), 0.5*(y[2:] - y[:-2])


def _transpose(dx, dy):
    """Adjoint of _slope, including boundary contributions."""
    gx = 0.5*(dx[:, 1:] + dx[:, :-1])
    gy = 0.5*(dy[1:] + dy[:-1])
    out = np.zeros_like(dx)
    out[:, :-1] -= gx
    out[:, 1:] += gx
    out[:-1] -= gy
    out[1:] += gy
    return out


def _prior(z, gray, strength):
    """Edge and second-difference priors in grid pitches, no height datum."""
    energy = 0.
    gz, gg = np.zeros_like(z), np.zeros_like(gray)
    for axis in (0, 1):
        a = np.moveaxis(gz, axis, 0)
        b = np.moveaxis(gg, axis, 0)
        d = np.diff(np.moveaxis(gray, axis, 0), axis=0)
        k = 1/0.07**2
        energy += 0.5*k*(d*d).sum()
        b[:-1] -= k*d
        b[1:] += k*d
        first = np.diff(np.moveaxis(z, axis, 0), axis=0)
        second = np.diff(first, axis=0)
        for residual, sigma, delta in ((first, 0.20, 0.12), (second, 0.08, 0.06)):
            factor = np.sqrt(1+(residual/delta)**2)
            weight = strength/sigma**2
            energy += weight*delta**2*(factor-1).sum()
            grad = weight*residual/factor
            if residual is first:
                a[:-1] -= grad
                a[1:] += grad
            else:
                a[:-2] += grad
                a[1:-1] -= 2*grad
                a[2:] += grad
    return energy, gz, gg


def _light(p, q, sun):
    """Unnormalized dot product and its partials in the illuminated region."""
    raw = sun[2] - sun[0]*p - sun[1]*q
    return np.maximum(raw, 0.10), -sun[0]*(raw > 0.10), -sun[1]*(raw > 0.10)


def _ratio(p, q, sun, mean, coupled):
    if not coupled:
        return sun[2]/mean[2], 0., 0.
    num, nx, ny = _light(p, q, sun)
    den, dx, dy = _light(p, q, mean)
    r = num/den
    return r, (nx-r*dx)/den, (ny-r*dy)/den


def _sensor(frame, use, col, jac, value):
    """Forward normalized splat and exact adjoint for fixed kernel support."""
    h, w = frame.shape
    offset = np.arange(-3, 5)[:, None, None]
    idx = np.floor(col).astype(np.int64) + offset
    dx = idx - col
    kernel = np.exp(-0.5*dx**2/_SIGMA**2) * ((idx >= 0) & (idx < w))
    weight = jac*kernel
    index = (idx.clip(0, w-1) + w*np.arange(h)[:, None]).ravel()

    def vertical(x):
        # Reflect padding gives the same linear operator in the adjoint.
        return gaussian_filter1d(x, _SIGMA, axis=0, mode="reflect", radius=3)

    def deposit(values):
        total = np.bincount(index, weights=values.ravel(), minlength=h*w)
        return vertical(total.reshape(h, w))

    mass = deposit(weight) + 1.e-12
    fitted = deposit(weight*value)/mass
    diff = (fitted-frame) * use / _NOISE
    factor = np.sqrt(1+(diff/2.5)**2)
    loss = 2.5**2 * (factor-1).sum()
    g = (diff/factor) / (_NOISE*mass)

    def backproject(values):
        return vertical(values).ravel()[index].reshape(dx.shape)

    denergy = backproject(g)
    dweight = denergy*value - backproject(g*fitted)
    dcol = (dweight*weight*dx).sum(axis=0) / _SIGMA**2
    djac = (dweight*kernel).sum(axis=0)
    dvalue = (denergy*weight).sum(axis=0)
    return loss, dcol, djac, dvalue


class _Problem:
    def __init__(self, images, rad, lights, limit, strength, coupled):
        self.images = images
        self.lights = lights
        self.mean = lights.mean(axis=0)
        self.limit, self.strength, self.coupled = limit, strength, coupled
        self.c, self.s = np.cos(rad), np.sin(rad)
        v, h, w = images.shape
        cx = (w-1)/2
        x = np.arange(w)-cx
        self.base = cx + x*self.c[:, None]
        # All hypotheses see the same inner sensor rectangle.
        border = cx*self.c-limit*np.abs(self.s)-2
        self.use = np.abs(x) <= border[:, None]
        self.gray_unit = _NOISE/np.sqrt(v)

        # Height preconditioner only. This is an invertible coordinate
        # change, not an extra quadratic penalty in the objective.
        lap = (4 - 2*np.cos(np.pi*np.arange(w)/w)
               - 2*np.cos(np.pi*np.arange(h)[:, None]/h))
        leverage = ((self.s-self.s.mean())**2).sum()
        spread = ((lights-lights.mean(axis=0))**2).sum()
        self.scale = 1/np.sqrt(0.05 + 2*leverage + 100*spread*lap
                               + strength*(25*lap + 100*lap**2))

    def initial(self, z):
        y = np.arange(z.shape[0])[:, None]
        cols = self.base[:, None, :] - self.s[:, None, None]*z
        gray = np.mean([map_coordinates(im, np.broadcast_arrays(y, u),
                                        order=1, mode="nearest")
                        for im, u in zip(self.images, cols)], axis=0)
        zh = self.limit*np.arctanh((z/self.limit).clip(-0.99, 0.99))
        return np.stack((dctn(zh, norm="ortho")/self.scale, gray/self.gray_unit)).ravel()

    def fields(self, x):
        a, b = x.reshape(2, *self.scale.shape)
        z = self.limit*np.tanh(idctn(a*self.scale, norm="ortho")/self.limit)
        return z, b*self.gray_unit

    def objective(self, x):
        z, gray = self.fields(x)
        p, q = _slope(z)
        loss, gz, gg = _prior(z, gray, self.strength)
        gp, gq = np.zeros_like(p), np.zeros_like(q)
        for i, frame in enumerate(self.images):
            c, s = self.c[i], self.s[i]
            ratio, dp, dq = _ratio(p, q, self.lights[i], self.mean, self.coupled)
            jac = c - s*p
            error, gu, gj, gv = _sensor(frame, self.use[i], self.base[i] - s*z,
                                        np.maximum(jac, 0.1), gray*ratio)
            loss += error
            gz -= s*gu
            gp += gv*gray*dp - s*gj*(jac > 0.1)
            gq += gv*gray*dq
            gg += ratio*gv
        gz += _transpose(gp, gq)
        ga = self.scale*dctn(gz*(1-(z/self.limit)**2), norm="ortho")
        return loss, np.stack((ga, gg*self.gray_unit)).ravel()


def _refine(images, angles, gsd, lights, maximum, step, baseline, strength, coupled):
    valid = baseline["valid"]

    def fallback(reason, steps=0):
        return dict(baseline, mode="matching_"+reason, iterations=steps)

    if not valid.any():
        return fallback("unsupported")
    if not np.isfinite(images).all():
        return fallback("missing")
    if np.min(lights[:, 2]) < 0.5 or np.max(np.abs(angles)) > 35:
        return fallback("oblique")
    if np.max(np.linalg.norm(lights-lights.mean(axis=0), axis=1)) < 0.02:
        return fallback("static")
    if np.any((images <= 0.) | (images >= 1.)):
        return fallback("clipped")
    problem = _Problem(images, np.deg2rad(angles), lights, maximum/gsd, strength, coupled)
    if np.min(problem.use.sum(axis=1)) < 6:
        return fallback("narrow")
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    initial = baseline["height_m"][tuple(nearest)]/gsd
    x = problem.initial(initial)
    n = x.size//2
    # Only reference radiance needs explicit bounds. Heights use tanh.
    opt = minimize(problem.objective, x, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)]*n + [(0., 1/problem.gray_unit)]*n,
                   options=dict(maxiter=100, maxcor=8, ftol=1.e-9))
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all() or opt.status not in (0, 1):
        return fallback("optimizer", opt.nit)
    z, _ = problem.fields(opt.x)
    p, q = _slope(z)
    for sun, c, s in zip(lights, problem.c, problem.s):
        incidence = sun[2] - sun[0]*p - sun[1]*q
        if np.any(valid & ((incidence <= 0.1) | (c - s*p <= 0.1))):
            return fallback("grazing", opt.nit)
    height = z*gsd
    saturated = valid & ((maximum-np.abs(height)) <= 0.5*step)
    confidence = baseline["confidence"]/(1+np.abs(z-initial))
    return dict(height_m=np.where(valid, height, np.nan), valid=valid.copy(),
                confidence=np.where(saturated, 0., confidence), saturated=saturated,
                mode="illumination" if coupled else "horizontal", iterations=opt.nit)


def _directions(sun_directions, views):
    sun = np.asarray(sun_directions)
    if (np.ma.isMaskedArray(sun_directions) or sun.dtype.kind not in "iuf"
            or sun.shape != (views, 3) or not np.isfinite(sun).all()
            or np.any(sun[:, 2] <= 0)):
        raise ValueError("need one finite upward sun direction (x, y, z) per view")
    sun = sun.astype(np.float64)
    sun /= np.abs(sun).max(axis=1, keepdims=True)
    return sun / np.linalg.norm(sun, axis=1, keepdims=True)


def estimate(images, angles_deg, gsd_m, sun_directions, *, max_abs_m=3., increment_m=0.10):
    """Estimate a map-grid height field in metres under calibrated sunlight.

    images[V,H,W] are co-centred linear intensities in [0,1]. angles_deg[V]
    have the sign convention of matching.estimate. sun_directions[V,3] point
    toward the Sun in x-right, y-down, z-up coordinates. All frames must use
    a common radiometric scale. A NaN gap triggers full stereo fallback.

    Returns height_m (invalid cells NaN), valid, saturated, confidence, mode,
    iterations. Confidence discounts the stereo score for large refinements.
    It is not a calibrated probability. The supported geometry is single-hit,
    fully lit terrain. No cast-shadow, pose or camera-gain model is fitted.
    """
    for value in (gsd_m, max_abs_m, increment_m):
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not np.isfinite(value) or value <= 0):
            raise ValueError("sampling and search parameters must be positive finite scalars")
    data = np.asarray(images)
    if (np.ma.isMaskedArray(images) or data.ndim != 3 or data.dtype.kind not in "iuf"
            or np.any((data < 0.) | (data > 1.))):
        raise ValueError("expected [V,H,W] linear gray images in [0,1] or NaN")
    lights = _directions(sun_directions, len(data))
    baseline = matching.estimate(images, angles_deg, gsd_m, min_m=-float(max_abs_m),
                                 max_m=max_abs_m, step_m=increment_m)
    return _refine(data.astype(float), np.asarray(angles_deg, float), float(gsd_m),
                   lights, float(max_abs_m), float(increment_m), baseline, _STRENGTH, True)
