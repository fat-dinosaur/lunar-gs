"""Analytic stereo fixtures. Integer pixel centres, axial depths in metres."""
import numpy as np

from native82_field import Input
from stereo78 import Stereo


def _panel(x, y):
    return (x >= 62) & (x < 66) & (y >= 23) & (y < 41)


def _intensity(x, y, near):
    # Two bounded continuous textures attached to the two planes.
    t = 0.61 * near
    return (124. + 23. * near + 31. * np.sin(.41*x + .32*y + t)
            + 29. * np.cos(.83*x - .24*y - 3.*t)
            + 26. * np.sin(.013*x*y + .19*x + t) + 14. * np.cos(.76*y + t))


def _trace(name, u, y, eye):
    # u is local to the specified eye. x and xf are left-chart coordinates.
    a, p, q = (7., 1./16., -1./32.) if name == "ramp" else (5., 0., 0.)
    x = (u + eye*(a - 64.*p + q*(y-32.))) / (1. - eye*p)
    xf = u + eye*13.
    if name == "step":
        near = xf >= 64.
    elif name == "slit":
        near = _panel(xf, y)
    else:
        near = np.zeros_like(u, dtype=bool)
    d = np.where(near, 13., a + p*(x-64.) + q*(y-32.))
    gray = np.rint(_intensity(np.where(near, xf, x), y, near)).astype(np.uint8)
    return gray, d


def cases():
    """Yield name, native Input, filled corrected disparity, axial truth."""
    k = Stereo(128, 64, 100., 100., 63.5, 31.5, .1, 68.75)
    core = (34, 12, 94, 52)
    x0, y0, x1, y1 = core
    crop = np.s_[y0:y1, x0:x1]
    v, u = np.indices((k.height, k.width), dtype=np.float64)
    x, y = u[crop], v[crop]
    anchors = (x % 4 == 0) & ((x < 62) | (x >= 66))
    for name in ("step", "ramp", "spike", "veil", "slit"):
        left, truth = _trace(name, u, v, 0)
        right, _ = _trace(name, u, v, 1)
        exact = truth[crop] + k.offset
        old = np.where(anchors, exact, np.nan)
        D = exact.copy()
        if name == "spike":
            D[(x == 64) & (y == 32)] = k.offset + 1.
        elif name == "veil":
            D[_panel(x, y)] = k.offset + 13.
        elif name == "slit":
            D.fill(k.offset + 5.)
        data = Input(k, core, np.stack((left, right)), old, -2, 22)
        data.check()
        data.legal(D)
        np.testing.assert_array_equal(D[anchors], old[anchors])
        yield name, data, D, k.fx * k.base / exact
