"""R371，外观重拟前后目标的中心差分和仿射消元。"""

import math
import runpy
from pathlib import Path

import numpy as np

profile = runpy.run_path(str(Path(__file__).with_name("transport.py")))["profile"]


def derivative(fn, x):
    return (fn(x+1e-5)-fn(x-1e-5))/2e-5


def test(left, sample, x, guard):
    def energy(z, fixed=None):
        right, weights = sample(z)
        if fixed is None:
            return profile(left, right, weights, guard)[-1]
        a, b = fixed
        return weights @ np.hypot(a*left+b-right, 0.01) / (weights.sum()+1e-12*guard)

    pair = profile(left, *sample(x), guard)[0]
    return derivative(lambda z: energy(z, pair), x), derivative(energy, x)


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    p = np.array([2., 3., 4.])
    jac = np.column_stack([np.ones(3), p-3])/5
    light = np.column_stack([p/5, np.ones(3)])
    w = np.array([0.25, 0.5, 0.25])
    for d in (0.5, 1.5):
        fitted = light @ np.array([1., -d/5])
        assert np.max(abs(fitted-(p-d)/5)) < 1e-12
    a, b = np.sqrt(w[:, None])*jac, np.sqrt(w[:, None])*light
    perpendicular = a-b @ np.linalg.lstsq(b, a, rcond=None)[0]
    assert np.linalg.norm(perpendicular) < 1e-12
    print("raw", w @ jac[:, 0]**2, "projected norm", np.linalg.norm(perpendicular))

    grid = np.array([1., 3., 5.])
    pixels = np.array([0.26, 0.36, 0.35, 0.45, 0.76, 0.86])

    def center(d):
        return np.interp(grid-d, np.arange(6), pixels), np.array([5., 6., 5.])/6

    def scale(t):
        return np.array([0.25, 1/3, 0.5]), np.exp(-0.5*t*np.array([0., 1., 1.]))

    for guard in (False, True):
        pos = test(np.array([0.25, 0.5, 0.75]), center, 0.5, guard)
        width = test(np.array([0.5, 1/3, 0.]), scale, 2*math.log(6/5), guard)
        assert np.allclose(pos, [-0.02434, 0.], atol=1e-5, rtol=0)
        assert np.allclose(width, [0.00483, -0.00947], atol=1e-5, rtol=0)
        print("guard", guard, "d frozen/refit", *pos, "t frozen/refit", *width)


if __name__ == "__main__":
    main()
