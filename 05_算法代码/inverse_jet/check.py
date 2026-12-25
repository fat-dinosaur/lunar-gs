"""Deterministic CPU checks. Run this file directly, with no observations."""

import argparse
import hashlib
import itertools
import json
import platform
from dataclasses import replace
from pathlib import Path

import numpy as np

from kernel import CoverageError, Screen, _partial, prepare


HERE = Path(__file__).resolve().parent
NS = (12, 24, 48, 96, 192)
PHASES = tuple(itertools.product((0.0, 0.23, 0.5, 0.81), repeat=2))
KAPPAS = (0.45, 0.9)
LIP = 1.7
STEP = 1e-6
A = np.array([[1.0, 0.19], [-0.13, 1.04]])


def lattice(n, extent=0.5):
    m = round(n * extent)
    k = np.arange(-m, m + 1)
    ij = np.stack(np.meshgrid(k, k), axis=-1)
    return ij / n, ij


def scene(xy, mode, t=0.0):
    """Analytic terrain projection and directional derivative at fixed centres."""
    out = xy @ A.T
    vel = np.zeros_like(xy, dtype=float)
    # direction, amplitude, spatial frequency, phase, t coefficient, t frequency
    waves = [
        ((.36, -.23), .092, (3.1, 2.2), .50, .14, (2.4, -3.2)),
        ((.36, -.23), .037, (2.4, -4.1), np.pi / 2 - .80, 0., (0., 0.)),
        ((.22, .31), .065, (-4.7, 2.2), -.64, .12, (3.3, 1.7)),
    ]
    for i, (b, amp, k, phase, scale, k2) in enumerate(waves[:2 + mode]):
        speed = (0.92 if i == 0 else 0.) + scale * np.sin(xy @ k2 + .37)
        height = amp * np.sin(xy @ k + phase) + t * speed
        out = out + height[..., None] * b
        vel = vel + speed[..., None] * b
    return out, vel


def exact_jacobian(x, mode, t=0.0):
    # Holomorphic sine permits an independent directional evaluation.
    return np.stack([scene(x + 1e-25j * e, mode, t)[0].imag / 1e-25
                     for e in np.eye(2)], axis=1)


def truth(x, mode):
    q, speed = scene(x, mode)
    return q, np.linalg.solve(exact_jacobian(x, mode), -speed)


def newton(q, mode, t):
    """Only for finite differences of the reference, never for splats."""
    x = np.linalg.solve(A, q)
    for _ in range(6):
        x -= np.linalg.solve(exact_jacobian(x, mode, t), scene(x, mode, t)[0] - q)
    if np.linalg.norm(scene(x, mode, t)[0] - q) > 1e-13:
        raise ArithmeticError("reference Newton iteration did not converge")
    return x


def discrete(xy, x, velocity, sigma, c, mask):
    """Dense true-intersection oracle, independent of the sparse kernel code."""
    d = (xy - x) / sigma
    w = np.exp(-.5 * np.sum(d*d, axis=-1))
    if mask is not None:
        w *= mask
    dw = w * ((d @ velocity) / sigma)
    z = w.sum()
    mean = np.sum(c * w) / z
    derivative = (np.sum(c * dw) - mean * dw.sum()) / z
    return np.array([mean, derivative])


def materials(xy, ij):
    smooth = .2 + .52 * np.sin(xy @ (3.4, -1.9) + .4) + .22 * xy[..., 1]
    board = (ij[..., 0] + ij[..., 1]) % 2
    edge = (5 * ij[..., 0] + 3 * ij[..., 1]) >= 0
    return {"smooth": smooth, "board": board}, {"all": None, "edge": edge}


def coarse_J(j):
    field = np.stack((j.P, j.dP), axis=1).reshape(j.shape + (2, 2))
    J = np.stack([_partial(field, j.h, axis, 1, width=3) for axis in (1, 0)], axis=-1)
    J = J.reshape(-1, 2, 2, 2)
    return replace(j, A=np.linalg.inv(J[:, 0]), dJ=J[:, 1])


def convergence():
    maxima, mass_min, count = {}, np.inf, 0
    for scale, n in enumerate(NS):
        xy, ij = lattice(n)
        fields, masks = materials(xy, ij)
        for mode in (0, 1):
            j = prepare(*scene(xy, mode), 1/n)
            low = coarse_J(j)
            for kappa in KAPPAS:
                s = Screen(j, kappa, LIP)
                rough = Screen(low, kappa, LIP)
                fixed = Screen(j, kappa, LIP)
                fixed._index(j, kappa/n, 3*kappa/n)
                for phase in PHASES:
                    x = np.array(phase) / n
                    q, velocity = truth(x, mode)
                    fits = {str(p): s.footprint(q, p) for p in (1, 2, 3)}
                    fits["3_lowJ"] = rough.footprint(q)
                    fits["3_cut"] = fixed.footprint(q)
                    for field, c in fields.items():
                        for mask_name, mask in masks.items():
                            ref = discrete(xy, x, velocity, kappa/n, c, mask)
                            for order, kernel in fits.items():
                                sample = kernel.sample(c, mask)
                                delta = np.abs(ref - sample[:2])
                                if not np.isfinite(delta).all():
                                    raise ArithmeticError("nonfinite comparison")
                                key = f"{field}/{mask_name}/{order}"
                                a = maxima.setdefault(key, np.zeros((len(NS), 2)))
                                a[scale] = np.maximum(a[scale], delta)
                                mass_min = min(mass_min, sample.mass)
                                count += 1
    rows, review = {}, []
    for key, err in sorted(maxima.items()):
        slope = np.polyfit(-np.log(NS[-3:]), np.log(err[-3:]), 1)[0]
        rows[key] = dict(maxima=err.tolist(), slopes=slope.tolist())
        label = key.split("/")[-1]
        if label.isnumeric():
            p = int(label) + int(key.startswith("smooth"))
            if np.any((slope < np.array([p, p-1]) - .5) & (err[-1] >= 1e-11)):
                review.append(key)
    return dict(ns=NS, comparisons=count, min_mass=mass_min, rows=rows, review=review)


def warp(xy, p, t=0.):
    x = xy[..., 0]
    v = xy.copy()
    if p == 2:
        v[..., 0] += 2 * np.log(np.cosh(4*x)) / 16
    elif p == 3:
        v[..., 0] += 3 * (x - np.tanh(4*x)/4) / 16
    v[..., 0] += t
    return v, np.broadcast_to([1., 0.], xy.shape)


def ghosts():
    rows = {}
    for n in (16, 64):
        xy, ij = lattice(n, extent=1.25)
        c = np.all(ij == 0, axis=-1).astype(float)
        q = np.array([1., 0.])
        for p in (2, 3):
            lo, hi = 0., 1.25
            for _ in range(60):
                mid = (lo+hi)/2
                if warp(np.array([mid, 0.]), p)[0][0] < 1.:
                    lo = mid
                else:
                    hi = mid
            x = np.array([(lo+hi)/2, 0.])
            ref = discrete(xy, x, np.zeros(2), .9/n, c, None)[0]
            j = prepare(*warp(xy, p), 1/n)
            s = Screen(j, .9, 1.5)
            values = {"reference": ref}
            for crop in (True, False):
                if not crop:
                    s._index(j, .9/n, np.inf)
                for guard in (True, False):
                    v = s._footprint(q, p, guard).sample(c).value
                    values[f"crop{int(crop)}_guard{int(guard)}"] = v
            rows[f"n{n}/p{p}"] = values
    review = [k for k, v in rows.items() if k.startswith("n64")
              and (v["crop0_guard0"] < .01 or max(v["crop1_guard0"], v["crop0_guard1"],
                                                   v["crop1_guard1"]) > 1e-12)]
    return dict(rows=rows, review=review)


def tangents():
    n = 24
    xy, ij = lattice(n)
    c = materials(xy, ij)[0]["smooth"]
    mask = materials(xy, ij)[1]["edge"]
    x = np.array([.23, .81]) / n
    q, velocity = truth(x, 1)
    rows = {}

    def check(name, analytic, f):
        fd = (f(STEP) - f(-STEP)) / (2*STEP)
        rows[name] = [float(analytic), float(fd), float(abs(analytic - fd))]

    def sample(t, p):
        s = Screen(prepare(*scene(xy, 1, t), 1/n), .9, LIP)
        return s.footprint(q, p).sample(c, mask)

    for p in (1, 2, 3):
        check(f"p{p}", sample(0., p).dot, lambda t: sample(t, p).value)
    ref = discrete(xy, x, velocity, .9/n, c, mask)
    check("oracle", ref[1], lambda t: discrete(xy, newton(q, 1, t), velocity, .9/n, c, mask)[0])

    # Isolate the two transition bands with a single unnormalised centre.
    def single(t, guard):
        j = prepare(*warp(xy, 2 if guard else 1, t), 1/n)
        s = Screen(j, 4 if guard else 2, 1.5)
        if not guard:
            s._index(j, 2/n, .16)
        f = s.footprint([.375 if guard else .175, 0.], 2)
        centre = np.flatnonzero(f.ids == len(c.ravel())//2).item()
        return f.w[centre], f.dw[centre]

    for name, guard in (("window", False), ("guard", True)):
        check(name, single(0., guard)[1], lambda t: single(t, guard)[0])
    review = [k for k, (a, _, err) in rows.items()
              if not np.isfinite(err) or err > 2e-6 * (1 + abs(a))]
    return dict(rows=rows, review=review)


def limits():
    n = 24
    xy, ij = lattice(n)
    c = xy[..., 0]
    speed = np.broadcast_to([-1., 0.], xy.shape)
    s = Screen(prepare(xy, speed, 1/n), .35, 1.)
    phase, errors = {}, []
    for phi in (0., .5):
        q = np.array([phi/n, 0.])
        ref = discrete(xy, q, np.array([1., 0.]), .35/n, c, None)
        phase[str(phi)] = float(ref[1])
        for p in (1, 2, 3):
            f = s.footprint(q, p)
            errors.extend(abs(np.array(f.sample(c)[:2])-ref))
            errors.extend(abs(np.array(f.sample(np.full_like(c, .7))[:2])-[.7, 0.]))
    f = s.footprint([0., 0.])
    try:
        f.sample(c, ij[..., 0] > n//3)
    except CoverageError:
        refused = True
    else:
        refused = False
    # The selected half-space drops the centre column as t crosses zero.
    jumps = []
    for t in (-STEP, STEP):
        st = Screen(prepare(xy + t*speed, speed, 1/n), .35, 1.)
        jumps.append(st.footprint([0., 0.]).sample(ij[..., 0] == 0, c >= t).value)
    err = float(max(errors))
    return dict(phase_dot=phase, continuous_dot=1., affine_constant_max=err, rejected=refused,
                mask_jump=jumps, review=[] if err <= 1e-10 and refused else ["limits"])


def compute():
    sha = {p: hashlib.sha256((HERE / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
           for p in ("kernel.py", "check.py", "theory.md", "protocol.md")}
    result = dict(python=platform.python_version(), numpy=np.__version__, source_sha256_lf=sha,
                  tangents=tangents(), limits=limits(), ghosts=ghosts(), convergence=convergence())
    return json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    payload = compute()
    if args.verify:
        if (HERE / "summary.json").read_text(encoding="utf-8") != payload:
            raise SystemExit("summary differs, inspect numerical and environment differences")
        print("identical summary")
    else:
        print(payload, end="")
