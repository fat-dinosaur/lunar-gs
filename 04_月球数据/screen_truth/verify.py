"""Run from the repository root. Writes only JSON to stdout."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "05_算法代码/positive_splat"
sys.path[:0] = [str(SRC), str(HERE.parent)]
from camera import Camera, D, PHASE, STEPS, material
import screen_truth as st


def hermite(area):
    # Independent Gaussian and uniform rules, with no CDF or density merging.
    u, w = np.polynomial.hermite.hermgauss(20)
    u *= np.sqrt(2.) * .75
    w /= np.sqrt(np.pi)
    if max(abs(u)) >= 6:
        raise ArithmeticError("quadrature beyond certified support")
    if area:
        s, p = np.polynomial.legendre.leggauss(8)
        u = (u[:, None] + .45 * s).ravel()
        w = np.outer(w, .5 * p).ravel()
    return np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2), np.outer(w, w).ravel()


def control(area):
    # Auxiliary frontoparallel plane with a vertical translation:
    # x = (1 - t / D) y. Independent full-Gaussian sinusoidal response.
    h = .5
    cam = Camera(0, 0, 0)
    cam.p[:] = 0
    cam.up, cam.tilt = 1., 0.
    cam.A = np.eye(2)
    cam.b[:] = 0.
    q = np.array([.37, -.21]) * h
    yy, w = st._rule(area, 64)
    var = .75**2 * (1 - 16 * np.exp(-32) / (np.sqrt(2*np.pi) * st._MASS))
    if area:
        var += .45**2 / 3
    moment = np.max(abs(np.r_[w.sum() - 1, w @ yy,
                        ((yy.T * w) @ yy - var * np.eye(2)).ravel()]))
    st._coverage(cam, q, h, area, 0.)
    x, dx = st._intersections(cam, q + h * yy, h, 0.)
    k = .99 * np.pi / h * np.array([.8, .6])
    angle = k @ q + .4
    power = (.75 * h)**2 * (k @ k)
    H = np.exp(-.5 * power)
    log_derivative = -power
    if area:
        a = .45 * h * k
        H *= np.prod(np.sin(a) / a)
        log_derivative += np.sum(a / np.tan(a) - 1)
    expected = H * np.array([np.sin(angle),
        -(np.cos(angle) * (k @ q) + np.sin(angle) * log_derivative) / D])
    measured = np.array([w @ np.sin(x @ k + .4), w @ (np.cos(x @ k + .4) * (dx @ k))])
    return dict(moment=float(moment), theory=expected.tolist(),
                absolute=abs(expected-measured).tolist())


def camera_crosscheck(cam, q, h, area, t):
    # Five fixed rays (including four extreme corners) solved by 2-D Newton
    # using only the original perspective projection and its Jacobian.
    y = q + h * (6.45 if area else 6.) * np.vstack((st._CORNERS, [0., 0.]))
    x = np.zeros_like(y)
    for _ in range(15):
        P, dP, J, _ = cam.project(x, t)
        if np.max(abs(P - y)) < 2.e-14:
            break
        x -= np.linalg.solve(J, (P - y)[..., None])[..., 0]
    else:
        raise ArithmeticError("independent camera Newton solve failed")
    dx = np.linalg.solve(J, -dP[..., None])[..., 0]
    u, du = st._intersections(cam, y, h, t)
    return [np.max(abs(x-u)), np.max(abs(dx-du))]


def rejected():
    cam = Camera(0, 0, 0)
    # Center remains on the patch but a corner of its PSF leaves it.
    x = np.array([8., 0.])
    trials = [(cam, cam.project(x)[0]), (cam, np.array([-1.e5, 0.]))]
    steep = Camera(0, 2, 0)
    steep.p = 1.2 * steep.v
    trials.append((steep, np.zeros(2)))
    # The anchor is inside this query, yet part of the support leaves the sheet.
    other = Camera(1, 2, 0)
    trials.append((other, np.array([2.5, 2.5])))
    errors = []
    for camera, q in trials:
        try:
            st.reference(camera, q, .5, area=True)
        except ArithmeticError as exc:
            errors.append(str(exc))
        else:
            raise AssertionError("missing coverage rejection")
    return errors


def main():
    controls = [control(area) for area in (False, True)]
    if max(max(r["moment"], *r["absolute"]) for r in controls) >= 1.e-12:
        raise AssertionError("plane or response moments")
    out = dict(controls=controls, rejections=rejected())
    out["python"] = platform.python_version()
    out["numpy"] = np.__version__
    out["sha256"] = {p.name: sha256(p.read_bytes()).hexdigest()
                     for p in (HERE/"__init__.py", HERE/"verify.py", HERE/"plan.md",
                               SRC/"camera.py", SRC/"moment.py", SRC/"grid.md")}
    for area in (False, True):
        u, w = hermite(area)
        rows = []
        for s, a, f, phase, h in product(range(3), range(3), range(3), PHASE, STEPS):
            cam = Camera(s, a, f)
            q = cam.project(h * np.array(phase))[0]
            coverage = st._coverage(cam, q, h, area, 0.)
            ref = st.reference(cam, q, h, area=area)
            fine = st._integrate(cam, q, h, area, 0., 96)
            x, dx = st._intersections(cam, q+h*u, h, 0.)
            y, g = material(x)
            alt = np.array([w @ y, w @ np.sum(g * dx, axis=-1)])
            dt = 1.e-5 * h
            minus = st.reference(cam, q, h, area=area, t=-dt)
            plus = st.reference(cam, q, h, area=area, t=dt)
            fd = (plus[0] - minus[0]) / (2 * dt)
            cross = camera_crosscheck(cam, q, h, area, dt)
            rows.append([*coverage, *abs(ref-fine), *abs(ref-alt), abs(fd-ref[1]), *cross])
        mx = np.max(rows, axis=0)
        out["area" if area else "center"] = dict(
            count=len(rows), min_depth_slope_margin=np.min(rows, axis=0)[:3].tolist(),
            max_refinement=mx[3:5].tolist(), max_hermite=mx[5:7].tolist(),
            max_fd=float(mx[7]), max_camera=mx[8:].tolist())
        if len(rows) != 1080 or not np.all(mx[3:] < [1.e-11]*4 + [1.e-7, 1.e-11, 1.e-11]):
            raise AssertionError(out)
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
