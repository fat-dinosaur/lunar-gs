"""Two-view profiled depth. Inputs are two linear images and numerical geometry only."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates
from .geometry import DEPTH, Layout, fixed, layout

__all__ = ["layout", "prepare", "estimate", "Estimate", "Layout", "Geometry"]


@dataclass(frozen=True, slots=True)
class Geometry:
    rc: np.ndarray
    lambert: np.ndarray
    law_axis: np.ndarray
    sums: np.ndarray


@dataclass(frozen=True, slots=True)
class Estimate:
    depth_m: float
    index: int
    edge: bool
    mse: float
    exponent: float | None
    gain_ratio: float | None
    axis_sd: float
    separation: float


def prepare(grid, *, suns, observers):
    """Known ENU unit vectors. This routine has no access to observations or truth."""
    if (type(grid) is not Layout or grid.slopes.shape != (2, 33, 1681) or
            grid.rc.shape != (2, 2, 33, 1681) or not np.isfinite(grid.rc).all() or
            grid.rc.min() < 3. or grid.rc.max() > 92.):
        raise ValueError("invalid numeric layout")
    p, q = grid.slopes
    den = np.sqrt(1.+p*p+q*q)

    def cosine(directions):
        v = fixed(directions)
        if v.shape != (2, 3) or np.max(abs(np.linalg.norm(v, axis=1)-1.)) > 1.e-7:
            raise ValueError("expected two ENU unit vectors")
        c = (v[:, 2, None, None]-p*v[:, 0, None, None]-q*v[:, 1, None, None])/den
        if not np.isfinite(c).all() or c.min() <= 0.:
            raise ValueError("unlit or back-facing candidate")
        return c

    inc = cosine(suns)
    sums = inc + cosine(observers)
    return Geometry(grid.rc, fixed(np.log(inc[1]/inc[0])),
                    fixed(np.log(sums[0]/sums[1])), fixed(sums))


def ratios(images, geometry):
    if type(geometry) is not Geometry:
        raise ValueError("numeric geometry required")
    if (type(images) is not np.ndarray or images.shape != (2, 96, 96)
            or images.dtype != np.float64 or not np.isfinite(images).all() or images.min() <= 0.):
        raise ValueError("expected two positive finite float64 linear images")
    values = np.stack([map_coordinates(image, rc, order=3, mode="constant", cval=np.nan)
                       for image, rc in zip(images, geometry.rc, strict=True)])
    if not np.isfinite(values).all() or values.min() <= 0.:
        raise ValueError("invalid resampling, no support trimming")
    return np.log(values[1])-np.log(values[0])


def center(z):
    return z-z.mean(axis=1, keepdims=True)


def profile(y, geometry, *, intercept=True):
    """Model log I2/I1 = log gain + log i2/i1 + exponent * log((i1+e1)/(i2+e2))."""
    a = y-geometry.lambert
    x = geometry.law_axis
    u, v = (center(a), center(x)) if intercept else (a, x)
    den = np.mean(v*v, axis=1)
    t = np.divide(np.mean(u*v, axis=1), den, where=den>1.e-24, out=np.zeros_like(den))
    t = np.clip(t, 0., 1.)
    r = a-t[:, None]*x
    return r, t


def finish(residual, geometry, *, intercept=True, exponent=None, profiled=False):
    """Profile data at the discrete winner. Only the depth gets sub-grid refinement."""
    r = center(residual) if intercept else residual
    losses = np.mean(r*r, axis=1)
    if losses.shape != DEPTH.shape or not np.isfinite(losses).all():
        raise ValueError("invalid profile")
    k = int(np.argmin(losses))
    edge = k == 0 or k == len(losses)-1
    shift = 0.
    if not edge:
        l, c, u = losses[k-1:k+2]
        curvature = l+u-2*c
        if curvature > 0.:
            shift = float(np.clip(.5*(l-u)/curvature, -.5, .5))
    d = float(DEPTH[k]+shift*(DEPTH[1]-DEPTH[0]))
    sd = float(np.std(geometry.law_axis[k]))
    t = None if exponent is None else float(exponent[k])
    gain = float(np.exp(residual[k].mean())) if intercept else 1.
    if profiled and intercept and sd <= 1.e-12:
        t = gain = None
    far = abs(DEPTH-DEPTH[k]) >= .5
    result = Estimate(d, k, edge, float(losses[k]), t, gain, sd,
                      float(losses[far].min()-losses[k]))
    return result, losses


def solve(y, geometry):
    r, t = profile(y, geometry)
    return finish(r, geometry, exponent=t, profiled=True)


def estimate(images, geometry):
    """One pair only. No model labels, generator, trial ID or observations from other pairs."""
    return solve(ratios(images, geometry), geometry)[0]
