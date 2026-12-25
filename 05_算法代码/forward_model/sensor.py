"""Differentiable sensor integrals on a visible orthographic profile.

Map and detector coordinates use the same nominal pitch. Heights point up.
The PSF is Gaussian and the pixel optionally integrates over a unit box.
"""
import numpy as np
from scipy.special import ndtr


def _gaussian(t, sigma):
    x = t/sigma
    return np.exp(-0.5*x*x)/np.sqrt(2*np.pi)


def kernel(t, sigma, box=True):
    """Normalized sensor kernel at a signed distance from pixel center."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("PSF standard deviation must be finite and positive")
    t = np.asarray(t, float)
    if not box:
        return _gaussian(t, sigma)/sigma
    return ndtr((t+0.5)/sigma) - ndtr((t-0.5)/sigma)


def moments(t, sigma, box=True):
    """Return integrals of K(r) and r K(r) on (-inf,t]."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("PSF standard deviation must be finite and positive")
    t = np.asarray(t, float)
    if not box:
        return ndtr(t/sigma), -sigma*_gaussian(t, sigma)

    def primitive(x, shift):
        cdf, pdf = ndtr(x/sigma), _gaussian(x, sigma)
        f = x*cdf + sigma*pdf
        g = 0.5*((x*x-sigma*sigma)*cdf + sigma*x*pdf)
        return f, g-shift*f

    # Evaluate only the transition region. Outside it the omitted tail has
    # negligible mass for the pixel scales tested here.
    band = 0.5+10*sigma
    mask = np.abs(t) < band
    v = t[mask]
    fp, gp = primitive(v+0.5, 0.5)
    fm, gm = primitive(v-0.5, -0.5)
    f, g = np.array(t >= band, dtype=float), np.zeros_like(t)
    f[mask] = fp-fm
    g[mask] = gp-gm
    return f, g


def _positions(projected, pixels):
    u, d = np.asarray(projected, float), np.asarray(pixels, float)
    if (u.ndim != 1 or d.ndim != 1 or len(u) < 2 or len(d) < 1
            or not np.isfinite(u).all() or not np.isfinite(d).all()
            or np.any(np.diff(u) <= 0)):
        raise ValueError("need one strictly increasing visible profile and finite pixels")
    return u, u[None, :]-d[:, None]


def _segments(projected, pixels, sigma, box):
    u, t = _positions(projected, pixels)
    f, g = moments(t, sigma, box)
    area = np.diff(f, axis=1)
    right = (np.diff(g, axis=1) - t[:, :-1]*area)/np.diff(u)
    return area-right, right, t


def weights(projected, pixels, sigma, *, box=True):
    """Pixel-by-vertex matrix. Uncovered rays are black, no renormalization."""
    left, right, t = _segments(projected, pixels, sigma, box)
    w = np.zeros_like(t)
    w[:, :-1] += left
    w[:, 1:] += right
    return w


def render(x, z, radiance, pixels, angle_deg, sigma, *, box=True):
    """Return predicted pixels, dI/dz and dI/dL for a single visible layer.

    A positive angle looks from +x. z and radiance are co-located vertices.
    The two Jacobians have shape [pixels, vertices]. Endpoint terms account
    for the boundary with black background even for partially covered pixels.
    """
    x, z, value = map(lambda v: np.asarray(v, float), (x, z, radiance))
    if (x.ndim != 1 or x.shape != z.shape or x.shape != value.shape
            or np.any(np.diff(x) <= 0) or not np.isfinite(value).all()
            or not -90. < angle_deg < 90.):
        raise ValueError("check vertex locations, heights, radiance and angle in degrees")
    angle = np.deg2rad(angle_deg)
    s = np.sin(angle)
    u = np.cos(angle)*x - s*z
    left, right, t = _segments(u, pixels, sigma, box)
    slope = np.diff(value)/np.diff(u)
    w, du = np.zeros_like(t), np.zeros_like(t)
    w[:, :-1] += left
    w[:, 1:] += right
    du[:, :-1] -= left*slope
    du[:, 1:] -= right*slope
    du[:, 0] -= kernel(t[:, 0], sigma, box)*value[0]
    du[:, -1] += kernel(t[:, -1], sigma, box)*value[-1]
    return w @ value, -s*du, w


def point_weights(x, projected, pixels, sigma, kind):
    """Normalized point splats, with selectable sampling-density correction."""
    u, t = _positions(projected, pixels)
    if kind == "unit":
        width = 1.
    elif kind in ("map", "area"):
        position = np.asarray(x) if kind == "map" else u
        width = np.gradient(position)
        width[[0, -1]] *= 0.5
    else:
        raise ValueError("unknown density model")
    w = kernel(t, sigma)*width
    total = w.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("no sampled surface support")
    return w/total


def edge_coverage(center, pixels, sigma, thickness, kind, jac=1.):
    """Foreground weight for a left half-plane above an opaque background."""
    if not np.isfinite(thickness) or thickness <= 0 or not np.isfinite(jac) or jac <= 0:
        raise ValueError("need positive optical thickness and positive projected area")
    fraction = moments(center-np.asarray(pixels), sigma)[0]
    if kind == "ray":
        return -np.expm1(-thickness)*fraction
    if kind == "post":
        return -np.expm1(-thickness*fraction)
    if kind == "density":
        return -np.expm1(-thickness*fraction/jac)
    raise ValueError("unknown edge model")
