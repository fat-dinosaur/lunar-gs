"""Compile a shape and two projectors into a numerical, label-free map."""
from dataclasses import dataclass
import numpy as np

DEPTH = np.linspace(-1., 3., 33)
DEPTH.flags.writeable = False
X, Y = (z.flatten() for z in np.meshgrid(np.linspace(-10., 10., 41), np.linspace(-10., 10., 41)))


@dataclass(frozen=True, slots=True)
class Layout:
    rc: np.ndarray
    slopes: np.ndarray


def fixed(a):
    z = np.array(a, dtype=np.float64, copy=True, order="C", subok=False)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite geometry")
    z.flags.writeable = False
    return z


def layout(*, width_m, center_m, projectors):
    """Call each A View.local only here. Retain neither its owner nor the shape object."""
    cx, cy = map(float, center_m)
    w = float(width_m)
    if not (len(projectors) == 2 and np.isfinite([w, cx, cy]).all() and w > 0.):
        raise ValueError("shape or cameras")
    f = np.exp(-.5*((X-cx)**2+(Y-cy)**2)/w**2)
    z = -DEPTH[:, None]*f[None]
    slopes = fixed([-z*(X-cx)/w**2, -z*(Y-cy)/w**2])
    x, y = np.broadcast_to(X, z.shape), np.broadcast_to(Y, z.shape)
    coords = []
    for project in projectors:
        u, r, ok = project(x, y, z)
        rc = fixed([r, u])
        if not (np.all(ok) and rc.shape == slopes.shape and rc.min() >= 3. and rc.max() <= 92.):
            raise ValueError("candidate exceeds inner interpolation support")
        coords.append(rc)
    return Layout(fixed(coords), slopes)
