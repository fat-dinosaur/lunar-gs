"""Limited synthetic checks only. Does not read the E017 study or any response tables."""
from itertools import product
from math import pi
from pathlib import Path
import sys

import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "positive_splat")]
from psf_baseline import METHODS, fit
from psf_baseline.detector import detector, ORDER
from psf_baseline.inverse import _solve
from camera import Camera, PHASE, lattice, material
from test_baseline import affine_case, axis_moments


def fmt(x):
    return " ".join(f"{v:.9g}" for v in np.atleast_1d(x))


def curved(method, area):
    trials = []
    # Five scales on one E015 phase plus a separate coarse phase with a
    # larger condition number. All three perturbations on each.
    for (phase, h), motion in product([(2, .5**i) for i in range(1, 6)] + [(5, .5)], range(3)):
        cam = Camera(1, 2, motion)
        g = lattice(h)
        c = material(g)[0]
        q = cam.project(h * np.array(PHASE[phase]))[0]
        p, dp = cam.project(g)[:2]
        k = fit(p, dp, q, h, area=area, method=method)
        y, j = k.apply(c)
        def at(t):
            z, dz = cam.project(g, t)[:2]
            return fit(z, dz, q, h, area=area, method=method).apply(c)[0]
        dt = 1.e-5 * h
        fd = (at(dt) - at(-dt)) / (2 * dt)
        higher = _solve(p, dp, q, h, area, method, 48)
        yh, jh = higher.apply(c)
        trials.append((abs(j-fd), abs(y-yh), abs(j-jh), k.residual, k.condition, k.steps,
                       np.maximum(-k.w, 0.).sum(), h * np.abs(k.dw).sum(), len(k.w)))
    worst = np.max(trials, axis=0)
    assert worst[0] < 1.e-6
    print(method, area, len(trials), fmt(worst))


def transfer(a):
    # Exact transform of the real symmetric standard normal cut at +/-8.
    return np.exp(-a*a/2) * erf((8 + 1j*a) / np.sqrt(2.)).real / erf(8 / np.sqrt(2.))


def stress(area):
    # Same surface, angles, phases and material as the R044 matched example,
    # now with E017's screen-space PSF and per-axis truncation.
    h = .5
    c, s = np.cos(np.deg2rad(20.)), np.sin(np.deg2rad(20.))
    g = lattice(h)
    u, v = g[..., 0], g[..., 1]
    p = np.stack([c * u, v], axis=-1)
    dp = np.broadcast_to([-s, 0.], p.shape)
    q = h * np.array(list(product([-.45, .45], [-1.35, -.45, .45, 1.35])))
    field = .5 + (.30 * np.cos(6*u) - .18 * np.cos(2*u)) * np.cos(.8*v)
    k = np.array([6./c, 2./c])
    amp = np.array([.30, -.18]) * transfer(.75*h*k) * transfer(.75*h*.8)
    if area:
        amp *= np.sinc(.45*h*k / pi) * np.sinc(.45*h*.8 / pi)
    def exact(t):
        phase = np.outer(q[:, 0] + s*t, k)
        scale = np.cos(.8 * q[:, 1])
        return (.5 + scale * (np.cos(phase) @ amp),
                -scale * (np.sin(phase) @ (amp*k*s)))
    value, truth = exact(0.)
    observation = exact(.01)[0]
    print("relative ground and detector bands", fmt([6*h/pi, max(k)*.9*h/pi]))
    print("stress", area, "true J0", fmt(truth[0]))
    for method in METHODS:
        for order in (ORDER, 48, 64):
            y, d = np.array([_solve(p, dp, x, h, area, method, order).apply(field) for x in q]).T
            step = d @ (observation-y) / (d @ d)
            print(method, area, order, "flips", sum(d*truth < 0),
                  "J0 step_mm max_abs_value max_abs_J",
                  fmt([d[0], 1000*step, abs(y-value).max(), abs(d-truth).max()]))


def main():
    for area in (False, True):
        xy, mass, lost = detector(area)
        m = axis_moments(area, 12)
        print("area", area, "rays", len(mass), "tail var axis_offset max_moment_error",
              fmt([lost, m[2], xy.max(), max(abs((xy[:, 0]**i) @ mass - m[i]) for i in range(13))]))
        for method in METHODS:
            print("affine", method, area, "max value and J errors", fmt(affine_case(method, area)))
    print("method area n max_abs_FD max_value_diff48 max_J_diff48 residual cond steps negative h_l1_dweight samples")
    for method, area in product(METHODS, (False, True)):
        curved(method, area)
    for area in (False, True):
        stress(area)


if __name__ == "__main__":
    main()
