"""E017. Continuous screen-space detector on the local E015 synthetic patch."""
from functools import lru_cache
from math import erf, erfc, pi, sqrt

import numpy as np

from camera import D, material, shape

__all__ = ["reference"]

_SIGMA = .75
_LIMIT = 8 * _SIGMA
_HALF = .45
_MASS = erf(8 / sqrt(2))
_CORNERS = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
_SIDES = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])


@lru_cache(maxsize=4)
def _rule(area, n):
    """Offsets in units of h. Split at the two knots of the convolved density."""
    if area:
        core = _LIMIT - _HALF
        wing = _LIMIT + _HALF
        parts = [(-wing, -core, 3 * n // 16), (-core, core, n), (core, wing, 3 * n // 16)]
    else:
        parts = [(-_LIMIT, _LIMIT, n)]
    offsets, weights = [], []
    for lo, hi, order in parts:
        u, w = np.polynomial.legendre.leggauss(order)
        s = (lo + hi) / 2 + u * ((hi - lo) / 2)
        if area:
            # Reflect before subtracting upper tails to avoid cancellation at +8 sigma.
            def tail(x):
                return .5 * erfc(x / (_SIGMA * sqrt(2)))
            density = np.array([tail(x - _HALF) - tail(min(x + _HALF, _LIMIT))
                                for x in abs(s)]) / (2 * _HALF * _MASS)
        else:
            density = np.exp(-.5 * (s / _SIGMA)**2) / (_SIGMA * sqrt(2 * pi) * _MASS)
        offsets.extend(s)
        weights.extend(w * density * ((hi - lo) / 2))
    weights = np.asarray(weights)
    if abs(weights.sum() - 1) > 2.e-13 or weights.min() <= 0:
        raise ArithmeticError("detector quadrature mass")
    # No numerical rescaling or removal of rays.
    y = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    return y, np.outer(weights, weights).ravel()


def _rays(cam, y):
    """At elevation z, the inverse camera ray has horizontal position a + b z."""
    u, v = y[:, :1], y[:, 1:]
    c, d, l = cam.up, cam.tilt, cam.v
    r = np.array([-l[1], l[0]])
    H = D * c + d * u
    if not np.all(H > 1.e-9):
        raise ArithmeticError("horizontal or inverted rays")
    a = (D * u * l + D * c * v * r) / H
    b = ((D * d - c * u) * l - v * r) / H
    return a, b


def _coverage(cam, q, h, area, t):
    """Sufficient checks over the entire closed support, not just its quadrature nodes."""
    if q.shape != (2,) or not np.isfinite([*q, h, t]).all() or not 0 < h <= .5:
        raise ValueError("finite screen point, time and 0 < h <= 0.5 required")
    p, K, c, d, l = cam.p, cam.K, cam.up, cam.tilt, cam.v
    if cam.field not in (0, 1, 2):
        raise ValueError("unknown E015 motion")
    L = 18 * h
    radius = h * (_LIMIT + (_HALF if area else 0))
    vmax = 1.4 * L if cam.field == 1 else 1.
    gmax = (0., np.hypot(1., .4), np.hypot(.67, .45))[cam.field]
    zmax = L * np.sum(abs(p)) + .5 * L**2 * np.sum(abs(K)) + abs(t) * vmax
    depth = D - L * abs(d) * np.sum(abs(l)) - c * zmax
    if not depth > 1.e-8:
        raise ArithmeticError("camera plane intersects depth enclosure")

    # The F_z bound uses all combinations of screen and object corners.
    _, b = _rays(cam, q + radius * _CORNERS)
    slopes = p + L * _CORNERS @ K
    lower = 1 - np.max(b @ slopes.T) - abs(t) * gmax * np.linalg.norm(b, axis=1).max()
    if not lower > 1.e-7:
        raise ArithmeticError("no uniqueness certificate")
    anchor = cam.project(np.zeros(2), t)[0]
    if not np.max(abs(anchor - q)) < radius - 1.e-9 * h:
        raise ArithmeticError("no interior coverage witness")

    # For each subedge one of four affine screen half-space tests must separate
    # the whole subedge. Bound quadratic interpolation and t V between endpoints.
    n = 32
    X = L * (_SIDES[:, None, :] + np.linspace(-1, 1, n+1)[None, :, None] *
             _SIDES[:, None, ::-1])
    z = X @ p + .5 * np.sum(X * (X @ K), axis=-1)
    limits = _SIDES @ q + radius
    coeff = _SIDES @ cam.b + limits * c / D
    linear = _SIDES @ cam.A + limits[:, None] * (d * l) / D
    gap = X @ linear.T + z[..., None] * coeff - limits
    sag = np.max(abs(np.diag(K))) * (2 * L / n)**2 / 8
    bound = np.minimum(gap[:, :-1], gap[:, 1:]) - abs(coeff) * (sag + abs(t) * vmax)
    margin = bound.max(axis=-1).min() / h
    if not margin > 1.e-8:
        raise ArithmeticError("screen support may leave local surface")
    return depth, lower, margin


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def _intersections(cam, y, h, t):
    """Compute x and x_t after checking coverage. Stable quadratic at t=0."""
    a, b = _rays(cam, y)
    Ka = a @ cam.K
    c0 = a @ cam.p + .5 * _dot(a, Ka)
    B = 1 - _dot(b, cam.p + Ka)
    disc = B**2 - 2 * c0 * _dot(b, b @ cam.K)
    if not np.all((disc > 0) & (B > 0)):
        raise ArithmeticError("no stable unperturbed branch")
    z = 2 * c0 / (B + np.sqrt(disc))
    # The root with positive F_z is the only one allowed on the patch.
    for _ in range(10):
        x = a + z[:, None] * b
        Kx = x @ cam.K
        V, grad = shape(cam.field, x)
        residual = z - (x @ cam.p + .5 * _dot(x, Kx) + t * V)
        slope = 1 - _dot(b, cam.p + Kx + t * grad)
        if not np.all(slope > 1.e-7):
            raise ArithmeticError("nonpositive implicit slope")
        if np.max(abs(residual)) <= 2.e-14 * h:
            if not np.max(abs(x)) < 18 * h:
                raise ArithmeticError("intersection outside local patch")
            return x, b * (V / slope)[:, None]
        z -= residual / slope
    raise ArithmeticError("intersection residual")


def _integrate(cam, q, h, area, t, order):
    _coverage(cam, q, h, area, t)
    y, w = _rule(area, order)
    x, dx = _intersections(cam, q + h * y, h, t)
    value, grad = material(x)  # h=0: no smoothing in object coordinates.
    out = np.array([w @ value, w @ _dot(grad, dx)])
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite integral")
    return out


def reference(cam, q, h, *, area: bool, t: float = 0.):
    """Return [radiance, d radiance/dt] for a fixed E015 screen query.

    Both modes use a normalized Gaussian restricted to +/-8 sigma per axis.
    area=True adds continuous uniform integration over a 0.9 h square.
    A missing local visibility certificate raises ArithmeticError.
    """
    if not isinstance(area, (bool, np.bool_)):
        raise TypeError("area must be a Boolean")
    return _integrate(cam, np.asarray(q, dtype=float), float(h), bool(area), float(t), 64)
