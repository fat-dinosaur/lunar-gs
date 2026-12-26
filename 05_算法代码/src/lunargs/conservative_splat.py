"""Small-patch static-light stereo with differentiable, normalized Gaussian splats.

All unknowns live on the original map grid. Subdivision changes only the
integration points. No scene generator, shape label, target region or
elevation reference is an input to the estimator.
"""
from numbers import Integral, Real

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize

from . import matching


_DEFAULT = 2
_SIGMA = 0.71
_NOISE = 0.015
_LEVELS = ("stereo", "unit", "area")


def _grid(n, k):
    """Piecewise linear interpolation and slope evaluated at cell midpoints.

    End values are extended constantly. At knots, take the arithmetic mean
    of the two one-sided derivatives. These matrices do not depend on z.
    """
    t = (np.arange(n*k)+0.5)/k-0.5
    delta = t[:, None]-np.arange(n)
    interp = np.maximum(1-np.abs(delta), 0.)
    interp[:, 0] += np.maximum(-t, 0.)
    interp[:, -1] += np.maximum(t-(n-1), 0.)
    location = np.floor(t).astype(int)
    edge = np.eye(n, k=1)-np.eye(n)
    edge[-1, -1] = 0.
    right = edge[np.maximum(location, 0)]*(t[:, None] >= 0.)
    left = edge[np.maximum(location-1, 0)]*(location[:, None] > 0)
    slope = np.where((t == location)[:, None], 0.5*(left+right), right)
    return t, interp, slope


def _loss(delta, mask):
    r = delta*mask/_NOISE
    return 0.5*(r*r).sum(), r/_NOISE, ((delta*mask)**2).sum()


def _prior(z, gray, cosines, sines):
    """First differences only. A barrier acts before the projected order flips."""
    gz = np.zeros_like(z)
    gb = np.zeros_like(gray)
    value = 0.
    for axis in (0, 1):
        dz = np.diff(z, axis=axis)
        db = np.diff(gray, axis=axis)
        value += 0.5*(1.4*(dz*dz).sum() + 100*(db*db).sum())
        grad = 1.4*dz
        if axis == 1:
            for c, s in zip(cosines, sines):
                violation = np.maximum(0., 0.15-c+s*dz)
                value += 50*(violation*violation).sum()
                grad += 100*s*violation
        a, b = (np.s_[:-1], np.s_[1:]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        gz[a] -= grad
        gz[b] += grad
        gb[a] -= 100*db
        gb[b] += 100*db
    return value, gz, gb


def _row_sample(frame, col):
    """Normalized Gaussian gather and derivative in detector columns."""
    offset = np.arange(-3, 5)[:, None, None]
    tap = np.floor(col).astype(int)+offset
    dx = tap-col
    weight = np.exp(-0.5*(dx/_SIGMA)**2)
    r = np.arange(frame.shape[0])[:, None]
    pixels = frame[r, tap.clip(0, frame.shape[1]-1)]
    total = weight.sum(axis=0)
    avg = (weight*pixels).sum(axis=0)/total
    grad = (weight*(pixels-avg)*dx).sum(axis=0)/(_SIGMA**2*total)
    return avg, grad


def _splat(target, use, vertical, col, mass, gray):
    """Forward scatter + exact adjoint with fixed neighboring detector taps."""
    n, w = col.shape[0], target.shape[1]
    index = np.floor(col).astype(int)+np.arange(-3, 5)[:, None, None]
    dx = index-col
    kernel = np.exp(-0.5*(dx/_SIGMA)**2)*((index >= 0) & (index < w))
    wt = kernel*mass
    indices = (index.clip(0, w-1)+w*np.arange(n)[:, None]).ravel()

    def deposit(v):
        rows = np.bincount(indices, weights=v.ravel(), minlength=n*w)
        return vertical @ rows.reshape(n, w)

    def pull(v):
        return (vertical.T @ v).ravel()[indices].reshape(dx.shape)

    denom = deposit(wt)+1.e-15
    image = deposit(wt*gray)/denom
    score, derivative, sq = _loss(image-target, use)
    g = derivative/denom
    energy_grad = pull(g)
    weight_grad = energy_grad*gray-pull(g*image)
    dcol = (weight_grad*wt*dx).sum(axis=0)/_SIGMA**2
    dmass = (weight_grad*kernel).sum(axis=0)
    dgray = (energy_grad*wt).sum(axis=0)
    return score, sq, dcol, dmass, dgray


class _Problem:
    def __init__(self, images, degrees, limit, method, subdivision):
        v, h, w = images.shape
        self.images = images
        self.method = method
        self.limit = limit
        self.c = c = np.cos(np.deg2rad(degrees))
        self.s = s = np.sin(np.deg2rad(degrees))
        cx = (w-1)/2
        self.native = cx+(np.arange(w)-cx)*c[:, None]
        inside_y = (np.arange(h) >= 2) & (np.arange(h) < h-2)
        x = np.abs(np.arange(w)-cx)
        # This sensor mask is fixed for all possible heights. Also require
        # each reported vertex to stay inside it throughout the search.
        bound = cx*c-np.abs(s)*limit-2.
        self.sensor = (x <= bound[:, None])[:, None, :] & inside_y[None, :, None]
        span = (np.floor(bound+cx)-cx-np.abs(s)*limit)/c
        self.support = (x <= span.min()) & inside_y[:, None]
        self.gather = gaussian_filter1d(images, 0.50, axis=1, radius=2)
        self.gray_unit = _NOISE/np.sqrt(v)
        lap = (4 - 2*np.cos(np.pi*np.arange(w)/w)
               - 2*np.cos(np.pi*np.arange(h)[:, None]/h))
        self.scale = 1/np.sqrt(0.04+2*((s-s.mean())**2).sum()+1.4*lap)
        self.k = subdivision
        if method != "stereo":
            y, self.iy, _ = _grid(h, subdivision)
            u, self.ix, self.dx = _grid(w, subdivision)
            self.base = cx + (u-cx)*c[:, None]
            dy = (np.arange(h)[:, None]-y)/_SIGMA
            self.vertical = np.exp(-0.5*dy**2)/subdivision

    def start(self, z):
        gray = np.mean([_row_sample(frame, u-s*z)[0]
                        for frame, u, s in zip(self.gather, self.native, self.s)], axis=0)
        zh = self.limit*np.arctanh((z/self.limit).clip(-0.99, 0.99))
        return np.stack((dctn(zh, norm="ortho")/self.scale, gray/self.gray_unit)).ravel()

    def fields(self, state):
        a, b = state.reshape(2, *self.images.shape[1:])
        z = self.limit*np.tanh(idctn(self.scale*a, norm="ortho")/self.limit)
        return z, self.gray_unit*b

    def _data(self, z, gray):
        loss, sq = 0., 0.
        if self.method == "stereo":
            gz, gb = np.zeros_like(z), np.zeros_like(gray)
            for frame, u, s in zip(self.gather, self.native, self.s):
                obs, jac = _row_sample(frame, u-s*z)
                value, grad, err = _loss(obs-gray, self.support)
                loss += value
                sq += err
                gz -= s*jac*grad
                gb -= grad
            return loss, sq, gz, gb

        z_sub = self.iy @ z @ self.ix.T
        b_sub = self.iy @ gray @ self.ix.T
        p_sub = self.iy @ z @ self.dx.T
        gz, gb, gp = (np.zeros_like(z_sub) for _ in range(3))
        for i, (frame, c, s) in enumerate(zip(self.images, self.c, self.s)):
            j = c-s*p_sub
            # The constant factor 1/k in x and 1/k in y preserves scale.
            mass = np.maximum(j, 0.05)/self.k if self.method == "area" else 1./self.k
            value, err, du, dm, dg = _splat(frame, self.sensor[i], self.vertical,
                                           self.base[i]-s*z_sub, mass, b_sub)
            loss += value
            sq += err
            gz -= s*du
            gb += dg
            if self.method == "area":
                gp -= s*dm*(j > 0.05)/self.k
        return (loss, sq, self.iy.T @ (gz @ self.ix + gp @ self.dx),
                self.iy.T @ gb @ self.ix)

    def objective(self, state):
        z, gray = self.fields(state)
        loss, gz, gb = _prior(z, gray, self.c, self.s)
        data, _, dz, db = self._data(z, gray)
        ga = self.scale*dctn((gz+dz)*(1-(z/self.limit)**2), norm="ortho")
        return loss+data, np.stack((ga, self.gray_unit*(gb+db))).ravel()


def _empty(shape, reason):
    return dict(height_m=np.full(shape, np.nan), valid=np.zeros(shape, bool),
                saturated=np.zeros(shape, bool), confidence=np.zeros(shape),
                mode=reason, iterations=0, evaluations=0, image_rmse=np.nan,
                folds=0, observations=0)


def _solve(data, degrees, gsd, maximum, step, method, subdivision, initial):
    valid = initial["valid"]
    if not valid.any():
        return _empty(valid.shape, "no_stereo_support")
    model = _Problem(data, degrees, maximum/gsd, method, subdivision)
    mask = valid & model.support
    if not mask.any():
        return _empty(valid.shape, "no_common_interior")
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    start = model.start(initial["height_m"][tuple(nearest)]/gsd)
    n = start.size//2
    result = minimize(model.objective, start, method="L-BFGS-B", jac=True,
                      bounds=[(None, None)]*n+[(0., 1/model.gray_unit)]*n,
                      options=dict(maxiter=60, maxcor=8, ftol=1.e-9))
    if (result.status not in (0, 1) or not np.isfinite(result.fun)
            or not np.isfinite(result.x).all()):
        return _empty(valid.shape, "optimizer_failed")
    z, gray = model.fields(result.x)
    _, err, _, _ = model._data(z, gray)
    observations = (int(model.support.sum())*len(data) if method == "stereo"
                    else int(model.sensor.sum()))
    fold = np.zeros_like(mask)
    for c, s in zip(model.c, model.s):
        reverse = c-s*np.diff(z, axis=1) <= 0
        fold[:, :-1] |= reverse
        fold[:, 1:] |= reverse
    folds = int(np.count_nonzero(fold & mask))
    mask &= ~fold
    height = z*gsd
    saturated = mask & ((maximum-np.abs(height)) <= 0.5*step)
    t = model.s/model.c
    dx = np.gradient(gaussian_filter(gray, 0.71), axis=1)
    info = ((t-t.mean())**2).sum()*gaussian_filter(dx*dx, 1.5)/_NOISE**2
    return dict(height_m=np.where(mask, height, np.nan), valid=mask, saturated=saturated,
                confidence=np.where(mask & ~saturated, info/(1+info), 0.), mode=method,
                iterations=int(result.nit), evaluations=int(result.nfev),
                image_rmse=float(np.sqrt(err/observations)), observations=observations,
                folds=folds)


def estimate(images, angles_deg, gsd_m, *, method="area", subdivision=_DEFAULT,
             max_abs_m=3., increment_m=0.10):
    """Static-light [V,H,W] calibrated grayscale in [0,1], metric heights.

    Projection u = cx + (x-cx) cos(angle) - height_m/gsd_m sin(angle).
    v = row. The reference is the common map plane. Input stacks must have
    finite values and common radiometry. No occlusion or cast-shadow model.

    Method 'area' uses projected areas, 'unit' uses equal masses, 'stereo'
    is an inverse warp on the native grid (subdivision ignored). For the two
    forward models subdivision changes quadrature, never surface resolution.

    Returns height_m (NaN outside support), valid, saturated, confidence,
    mode, iterations, evaluations, image_rmse, observations and folds.
    Confidence is an uncalibrated local texture cue. image_rmse is in each
    model's own fitting domain. A capped iteration count is not convergence.
    """
    if not isinstance(method, str) or method not in _LEVELS:
        raise ValueError("method must be area, unit or stereo")
    if (not isinstance(subdivision, Integral) or isinstance(subdivision, bool)
            or subdivision not in (1, 2, 3)):
        raise ValueError("subdivision must be 1, 2 or 3")
    for value in (gsd_m, max_abs_m, increment_m):
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not np.isfinite(value) or value <= 0):
            raise ValueError("sampling and search parameters must be positive finite scalars")
    data = np.asarray(images)
    if (np.ma.isMaskedArray(images) or data.ndim != 3 or data.dtype.kind not in "iuf"
            or not np.isfinite(data).all() or min(data.shape[1:]) < 8
            or np.any((data < 0.) | (data > 1.))):
        raise ValueError("expected finite [V,H,W] grays in [0,1], at least 8x8")
    initial = matching.estimate(images, angles_deg, gsd_m, min_m=-float(max_abs_m),
                                max_m=max_abs_m, step_m=increment_m)
    return _solve(data.astype(float), np.asarray(angles_deg, float), float(gsd_m),
                  float(max_abs_m), float(increment_m), method, int(subdivision), initial)
