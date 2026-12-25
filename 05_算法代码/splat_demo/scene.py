"""An analytic height field imaged by orthographic ray/surface intersection.

The forward simulator has no dependency on PyTorch or the splat renderer.
Coordinates and the returned surface function are in grid pitches.
"""

import numpy as np


def _r2(x, y, n):
    return ((x + 0.06 * n)**2 + (y - 0.025 * n)**2) / (0.185 * n)**2


def _terrain(x, y, n):
    q = _r2(x, y, n)
    return n * (
        -0.055 * np.exp(-1.50 * q)
        + 0.014 * np.exp(-((q - 1.0) / 0.42)**2)
        + 0.011 * np.sin(2 * np.pi * (x + 0.3 * y) / n)
        + 0.006 * np.cos(2 * np.pi * (0.5 * x - y) / n)
    )


def _texture(x, y):
    return (0.48 + 0.16 * np.sin(0.84 * x + 0.16 * y)
            + 0.12 * np.cos(0.47 * x - 0.68 * y)
            + 0.08 * np.sin(1.57 * x + 0.08 * y) * np.cos(0.18 * y)
            + 0.06 * np.sin(0.31 * x + 0.20 * y))


def _grid(n):
    axis = np.arange(n, dtype=np.float64) - (n - 1) / 2
    return np.meshgrid(axis, axis)


def observations(n, angles_deg):
    """Trace four subpixel rays in u. Outside the finite square is black."""
    u, y = _grid(n)
    views = []
    for angle in angles_deg:
        a = np.deg2rad(angle)
        c, s = np.cos(a), np.sin(a)
        # For these angles, u(x) is monotone. Bisection covers the patch
        # and its analytic extension. There is no hidden-surface ambiguity.
        target = u[..., None] + np.array([-3., -1., 1., 3.]) / 8
        lo, hi = np.full_like(target, -n), np.full_like(target, n)
        for _ in range(36):
            x = (lo + hi) * 0.5
            lower = x * c - _terrain(x, y[..., None], n) * s < target
            lo, hi = np.where(lower, x, lo), np.where(lower, hi, x)
        x = (lo + hi) * 0.5
        error = x * c - _terrain(x, y[..., None], n) * s - target
        if np.abs(error).max() > 1e-7:
            raise ArithmeticError("ray intersection did not converge")
        gray = np.where(np.abs(x) <= n / 2, _texture(x, y[..., None]), 0.0)
        views.append(gray.mean(axis=-1))
    return np.asarray(views, dtype=np.float32)


def reference(n, gsd_m):
    """Generate evaluation-only heights (metres), floor and rim masks."""
    x, y = _grid(n)
    q = _r2(x, y, n)
    return _terrain(x, y, n) * gsd_m, q <= 0.20**2, np.abs(q - 1.0) <= 0.20
