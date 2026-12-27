"""Deterministic artificial scenes. This module is not imported by the renderer."""
import numpy as np

from . import Camera, Surface

axis = np.arange(-4., 5.)
grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
views = (Camera(.45), Camera(-.32))
# amplitude of z and rho, horizontal wave vector in rad/m, separate phases in rad
waves = {
    "smooth": ((.18, .09, .67, .31, .25, -.41), (.105, .055, -.23, .98, -.33, .72)),
    "short": ((.076, .098, 2.53, 1.67, -.2, .71), (.036, .045, -.95, 2.2, .55, -.26))
}


class Analytic:
    """Reference independent of the patch basis. Used for projection and scoring only."""
    def __init__(self, name):
        self.name = name

    def jets(self, points, direction=None, *, second=False, parts=False):
        if direction is not None or second or parts:
            raise ValueError("truth only")
        x, y = points.T
        out = np.zeros((len(x), 3, 2))
        if self.name == "saddle":
            out[:, 0, 0] = .035*x*x - .02*y*y + .024*x*y + .05*x - .05*y - .08
            out[:, 1, 0] = .07*x + .024*y + .05
            out[:, 2, 0] = -.04*y + .024*x - .05
            out[:, 0, 1] = .6 + .004*x*x + .008*y*y + .01*x*y + .016*y - .01*x
            out[:, 1, 1] = .008*x + .01*y - .01
            out[:, 2, 1] = .016*y + .01*x + .016
        else:
            out[:, 0, 1] = .6
            for a, b, kx, ky, t, q in waves[self.name]:
                phase = (kx*x + ky*y)[:, None] + [t, q]
                out[:, 0] += np.sin(phase)*[a, b]
                out[:, 1] += kx*np.cos(phase)*[a, b]
                out[:, 2] += ky*np.cos(phase)*[a, b]
        return out, None, None


def build(name, kernel, order):
    c = Analytic(name).jets(grid)[0].transpose(0, 2, 1)
    return Surface(grid, c, kernel=kernel, radius=1.01 if order == 2 else None)


def perturb():
    """All six channels excited. No random group or sample input."""
    return .1*np.sin(np.arange(6*len(grid)).reshape(-1, 2, 3)*1.39 + .48)


def strip(c, common=False):
    xy = [[0., c], [0., -c]]
    coeff = [[[.3, 0., 0.], [.5, .1, 0.]],
             [[-.3, 0., 0.], [.5, .1 if common else -.1, 0.]]]
    return Surface(xy, coeff, scale=1.)
