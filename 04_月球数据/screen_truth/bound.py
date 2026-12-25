"""Check the analytic t=0 quadrature bound in README.md (float, no directed rounding)."""
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "05_算法代码/positive_splat"), str(HERE.parent)]
from camera import AMP, BIAS, Camera, D, FREQ, PHASE, STEPS
from screen_truth import _dot


def norm(x):
    return np.linalg.norm(x, axis=-1)


def boxes(real, imag, axis):
    # One coordinate complex (upper half by conjugacy), the other real.
    # A cell has half width .1 m in each of the three real coordinates.
    def centers(limit):
        a = .1 + .2 * np.arange(int(np.ceil(limit / .2)) + 1)
        return np.r_[-a, a]
    u, v, i = np.meshgrid(centers(real), centers(3.6), centers(imag))
    y = np.column_stack(((u + 1j * i).ravel(), v.ravel()))
    d = (.1 * np.sqrt(2), .1)
    return (y, d) if axis == 0 else (y[:, ::-1], d[::-1])


def enclosure(cam, y, d):
    c, j, l = cam.up, cam.tilt, cam.v
    r = np.array([-l[1], l[0]])
    u, v = y[:, 0], y[:, 1]
    H = D * c + j * u
    a = (D*u[:, None]*l + D*c*v[:, None]*r) / H[:, None]
    b = ((D*j - c*u[:, None])*l - v[:, None]*r) / H[:, None]
    B = 1 - _dot(b, cam.p + a @ cam.K)
    c0 = a @ cam.p + .5 * _dot(a, a @ cam.K)
    F = np.sqrt(B**2 - 2 * c0 * _dot(b, b @ cam.K))
    z = 2 * c0 / (B + F)
    x = a + b * z[:, None]

    # Perturbations of b and a+bz at fixed z.
    du, dv = d
    if not np.all(abs(H) > j * du):
        raise ArithmeticError("ray direction")
    beta = (np.hypot(D, j*abs(v)) * du / abs(H) + dv) / (abs(H) - j * du)
    E = abs(D*c - z) * beta
    bmax = norm(b) + beta
    g = norm(cam.p + x @ cam.K)
    K = np.linalg.norm(cam.K, 2)
    A = F.real - g * beta - bmax * K * E
    C = g * E + .5 * K * E**2
    disc = A**2 - 2 * bmax**2 * K * C
    if not np.all((A > 0) & (disc > 0)):
        raise ArithmeticError("no holomorphic branch certificate")
    lower = np.sqrt(disc)
    Z = 2 * C / (A + lower)
    delta = E + bmax * Z
    amp = AMP * np.exp(abs(x.imag @ FREQ.T) + delta[:, None] * norm(FREQ))
    value = .49 + np.sum(amp, axis=1)
    gradient = amp @ norm(FREQ)
    velocity = np.maximum(np.hypot(1, .4) * (norm(x) + delta),
                          np.exp(abs(x.imag @ np.array([.67, -.45])) + .81 * delta))
    derivative = gradient * velocity * bmax / lower
    return [lower.min(), value.max(), derivative.max()]


def panel(wing):
    rho, n, R = (3., 12, .45) if wing else (2., 64, 6.)
    a, b = R * (rho + 1/rho) / 2, R * (rho - 1/rho) / 2
    real, imag = .5 * (a + .75 + (6 if wing else 0)), .5 * b
    rows = []
    for axis in range(2):
        y, d = boxes(real, imag, axis)
        for s, i in product(range(3), repeat=2):
            rows.append(enclosure(Camera(s, i, 0), y, d))
    factor = (a + .45) / .9 if wing else 1.
    distance = 5.55 - a if wing else 0.
    density = .54 * factor * np.exp((b**2 - distance**2) / (2 * .75**2))
    M = np.maximum(1., np.max(rows, axis=0)[1:])
    error = 4 * (2*R) * density * M / (1 - 1/rho) * rho**(-2*n)
    return error, dict(min_real_slope=float(np.min(rows, axis=0)[0]),
                       max_field=M.tolist(), density=float(density), error=error.tolist())


def main():
    qmax = max(np.max(abs(Camera(s, i, 0).project(h * np.array(PHASE))[0])) / h
               for s, i, h in product(range(3), range(3), STEPS))
    if not qmax < .75 or not np.isrealobj(BIAS):
        raise AssertionError("geometry or phase assumption")
    e0, core = panel(False)
    e1, wing = panel(True)
    one = e0 + 2 * e1
    tensor = one * (2 + one)
    if not np.all(tensor < 1.e-14):
        raise AssertionError("quadrature bound")
    print(json.dumps(dict(q_over_h=float(qmax), core=core, wing=wing,
                          tensor=tensor.tolist()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
