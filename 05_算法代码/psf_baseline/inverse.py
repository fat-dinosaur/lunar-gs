"""Fixed-screen inverse interpolation and fused material weights on a regular grid."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import make_interp_spline

from .detector import detector, ORDER

METHODS = ("inv_cubic4", "inv_high10")
TOL = 5.e-13
MAX_STEPS = 10


class Rejected(ValueError):
    """Input, domain or numerical failure. No alternative estimator is used."""


@dataclass
class Kernel:
    index: tuple
    w: np.ndarray
    dw: np.ndarray
    residual: float
    condition: float
    steps: int

    def apply(self, material):
        c = material[self.index]
        return float(self.w @ c), float(self.dw @ c)


@lru_cache(maxsize=16)
def _slopes(n):
    # Centered first difference, with quadratic one-sided endpoint estimates.
    d = (np.eye(n, k=1) - np.eye(n, k=-1)) / 2
    d[0, :3] = (-1.5, 2., -.5)
    d[-1, -3:] = (.5, -2., 1.5)
    return d


@lru_cache(maxsize=16)
def _spline(n):
    # A unit vector at each sample gives weights in sample space, including
    # the inverse B-spline collocation transform. No image data are used.
    return make_interp_spline(np.arange(n, dtype=float), np.eye(n), k=9)


def _basis(x, n, method):
    if method == "inv_high10":
        basis = _spline(n)
        return basis(x), basis(x, nu=1)
    # Keys cubic convolution a=-1/2, written as Hermite cubics. C1 at knots.
    i = np.minimum(np.floor(x).astype(int), n - 2)
    a = x - i
    b = 1. - a
    rows = np.arange(len(i))
    m = _slopes(n)
    left, right = m[i], m[i + 1]
    val = (a * b*b)[:, None] * left - (a*a * b)[:, None] * right
    val[rows, i] += (1. + 2*a) * b*b
    val[rows, i + 1] += (1. + 2*b) * a*a
    grad = (b * (1. - 3*a))[:, None] * left + (a * (3*a - 2.))[:, None] * right
    grad[rows, i] -= 6*a*b
    grad[rows, i + 1] += 6*a*b
    return val, grad


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _maps(maps, u, du, v, dv):
    """Values and Jacobian rows of the interpolated projection."""
    for p in maps:
        vp = v @ p
        yield _dot(vp, u), _dot(vp, du), _dot(u @ p.T, dv)


def _check_condition(a, b, c, d, sign):
    det = a*d - b*c
    if np.any(sign * det <= 0.) or not np.isfinite(det).all():
        raise Rejected("non-invertible or orientation change")
    # For 2 x 2, ||J||_F^2 / |det(J)| = cond_2 + 1/cond_2.
    trace = (a*a + b*b + c*c + d*d) / abs(det)
    high = float(np.max(trace))
    if not np.isfinite(high) or high > 1.e8:
        raise Rejected("ill-conditioned projection")
    return det, .5 * (high + np.sqrt(max(0., high*high - 4.)))


def _solve(P, dP, q, h, area, method, order):
    ny, nx = P.shape[:2]
    iy, ix = ny // 2, nx // 2
    # Normalize before interpolation. X=(x,y) is expressed in lattice indices.
    z = (P - q) / h
    maps = np.ascontiguousarray(np.moveaxis(z, 2, 0))
    offset, mass, _ = detector(area, order)
    a, c = (z[iy, ix + 1] - z[iy, ix - 1]) / 2
    b, d = (z[iy + 1, ix] - z[iy - 1, ix]) / 2
    sign = np.sign(a*d - b*c)
    det, worst = _check_condition(a, b, c, d, sign)
    r, s = (offset - z[iy, ix]).T
    x = ix + (d*r - b*s) / det
    y = iy + (a*s - c*r) / det

    for steps in range(MAX_STEPS + 1):
        # Project trial steps into the rectangle. Never accept a clipped point
        # without verifying the two original screen equations for every ray.
        x = np.clip(x, 0., nx - 1.)
        y = np.clip(y, 0., ny - 1.)
        u, du = _basis(x, nx, method)
        v, dv = _basis(y, ny, method)
        (px, a, b), (py, c, d) = _maps(maps, u, du, v, dv)
        det, cond = _check_condition(a, b, c, d, sign)
        worst = max(worst, cond)
        r, s = offset[:, 0] - px, offset[:, 1] - py
        residual = float(np.max(np.maximum(abs(r), abs(s))))
        if residual <= TOL:
            break
        x += (d*r - b*s) / det
        y += (a*s - c*r) / det
    else:
        raise Rejected("inverse outside grid or Newton failed")
    if min(x.min(), y.min(), nx - 1. - x.max(), ny - 1. - y.max()) <= 1.e-12:
        raise Rejected("inverse on grid boundary")

    # Implicit derivative of the converged interpolated map at a fixed ray.
    dp = np.ascontiguousarray(np.moveaxis(dP / h, 2, 0))
    r = -_dot(v @ dp[0], u)
    s = -_dot(v @ dp[1], u)
    dx = (d*r - b*s) / det
    dy = (a*s - c*r) / det
    w = v.T @ (mass[:, None] * u)
    dw = v.T @ ((mass * dx)[:, None] * du) + dv.T @ ((mass * dy)[:, None] * u)
    if not (abs(w.sum() - 1.) < 1.e-10 and h * abs(dw.sum()) < 1.e-8
            and np.isfinite(w).all() and np.isfinite(dw).all()):
        raise Rejected("partition or tangent failure")
    index = np.nonzero((w != 0.) | (dw != 0.))
    return Kernel(index, w[index], dw[index], residual, worst, steps)


def fit(P, dP, q, h, *, area: bool, method: str):
    """Read projections only. Return weights in (row, column) index order."""
    if method not in METHODS or not isinstance(area, (bool, np.bool_)):
        raise Rejected("invalid method or detector mode")
    try:
        P, dP, q = (np.asarray(x, dtype=np.float64) for x in (P, dP, q))
        h = float(h)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Rejected("input conversion") from exc
    if (P.ndim != 3 or P.shape[-1] != 2 or dP.shape != P.shape or q.shape != (2,)
            or min(P.shape[:2]) < (10 if method == "inv_high10" else 4)
            or not (np.isfinite(h) and h > 0)
            or not all(np.isfinite(x).all() for x in (P, dP, q))):
        raise Rejected("invalid grid or query")
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
            return _solve(P, dP, q, h, bool(area), method, ORDER)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise Rejected("numeric failure") from exc
