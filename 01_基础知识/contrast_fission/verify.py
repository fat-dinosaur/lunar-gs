"""Reproducible artificial checks for E025. No external input and no fitted cutoffs."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import json
import sys
from pathlib import Path
from math import sqrt, pi
from statistics import NormalDist
import numpy as np
from scipy.integrate import quad
from scipy.stats import chi, norm
from bounds import grid, fission, prepare, scores, normalized, radius, choose, joint
from bounds import critical2, robust_bounds


PATH = Path(__file__).with_name("results.json")
SEED, N, M, DELTA = 250425, 2500, 999, 0.05
KINDS = ("two", "one", "joint", "cap", "ball")


def wilson(k, n):
    z = NormalDist().inv_cdf(0.975)
    frac = k/n
    denom = 1+z*z/n
    center = (frac+z*z/(2*n))/denom
    width = z*sqrt((frac*(1-frac)+z*z/(4*n))/n)/denom
    return [round(frac, 6), round(max(0., center-width), 6), round(min(1., center+width), 6)]


def plane(v, B):
    # Fixed number of robust refits, 0.25 m Huber cutoff, no validation feedback.
    estimate = B @ np.linalg.lstsq(B, v, rcond=None)[0]
    for _ in range(4):
        weights = 0.25/np.maximum(0.25, np.abs(estimate-v))
        estimate = B @ np.linalg.solve(B.T @ (weights[:, None]*B), B.T @ (weights*v))
    return estimate


def check_design():
    B, _, ops = grid(7)
    xy = B[:, 1:]-3
    r2 = np.sum(xy**2, axis=1)
    pit = -np.exp(-r2/3)+0.23*np.exp(-((np.sqrt(r2)-2.2)/0.5)**2)
    L = np.column_stack((0.33*np.exp(-r2/3), 0.19*np.cos(1.15*xy[:, 1])*np.cos(0.9*xy[:, 0])))
    dist2 = np.sum((xy[:, None, :]-xy[None, :, :])**2, axis=2)
    kernels = []
    for width in (0.42, 0.9, 1.7):
        kernel = np.exp(-dist2/(2*width**2))
        kernels.append(kernel/kernel.sum(axis=1, keepdims=True))
    weights = np.vstack((np.eye(3), (1-np.eye(3))/2, np.ones(3)/3))
    return B, ops, pit, L, kernels, weights


def simulate(depth, seeds):
    B, ops, pit, L, kernels, weights = check_design()
    x = pit*depth
    trend = B @ np.array([8., 0.43, -0.31])
    data, split, cal = [np.random.default_rng(s) for s in seeds]
    counts = {k: np.zeros(4, dtype=int) for k in KINDS}
    drift = 0.
    for _ in range(N):
        xi, z = data.standard_normal(2), split.standard_normal(2)
        y = x + trend + L @ xi
        T, V = fission(y, L, z, 1.)
        training_plane = plane(T, B)
        D = np.column_stack([K @ T - training_plane for K in kernels])
        base = 0.88*plane(y, B) + 0.12*y
        ad, U, H = prepare(ops, D, L)
        a = scores(ops, ad, V, base)
        trial_error = weights @ U @ (xi-z)
        exact_scores = scores(ops, ad, x, base)
        drift = max(drift, float(np.max(abs((a-exact_scores) @ weights.T-trial_error))))
        fresh = cal.standard_normal((M, 2))
        for kind in KINDS:
            penalty = radius(U, weights, 1., kind, delta=DELTA, sims=fresh)
            alpha, bound, index = choose(a, H, weights, penalty)
            truth = np.array([np.sum((A @ (x-base))**2)
                              - np.sum((A @ (x-base-D @ alpha))**2) for A in ops])
            # Four unconditional counts. No choice between differently calibrated methods.
            counts[kind] += [np.any(trial_error > penalty + 1e-10), index >= 0,
                             np.any(truth < bound-1e-10), np.any(truth < -1e-10)]
    results = {}
    for key, vals in counts.items():
        if vals[0] > 180 or vals[3] > vals[2] or vals[2] > vals[0]:
            raise ArithmeticError((key, vals))
        results[key] = dict(counts=vals.tolist(), wilson95=[wilson(v, N) for v in vals])
    if drift > 2e-12:
        raise ArithmeticError("loss identity")
    return dict(depth_m=depth, results=results)


def stress():
    critical = norm.isf(DELTA/4)
    records = []
    for p in (16, 256, 1024, 4096):
        for rho in (1., 0.9, 0.75, 1.1):
            a, b = abs(1-rho)/sqrt(2*(1+rho)), sqrt(2*rho/(1+rho))
            # Integrate over projected norm. The omitted chi tail is <= 2e-13.
            def prob(c):
                def integrand(v):
                    return norm.sf((c-a*v)/b)*chi.pdf(v, p)
                value, err = quad(integrand, chi.ppf(1e-13, p), chi.isf(1e-13, p),
                                  epsabs=1e-11, epsrel=1e-11)
                if err > 1e-8:
                    raise ArithmeticError("quadrature")
                return round(value, 10)
            records.append(dict(p=p, rho=rho, false_move=prob(critical),
                                variance_only=prob(critical*sqrt((1+rho)/2))))
    return records


def support_checks(rng):
    # A common metric direction with cancellation. Simulators never condition on z.
    samples = rng.standard_normal((M, 2))
    U = np.array([[[1., 0.], [-0.98, 0.02]], [[1., 0.], [-0.98, 0.02]]])
    mix = np.array([[0.5, 0.5]])
    W = normalized(U)
    costs = {name: round(float(radius(U, mix, 1., name, sims=samples)[0, 0]), 10)
             for name in KINDS}
    intervals = {}
    for name, arc, gaps in (("one_ray", 0., [2*pi]), ("two_axes", 0., [pi/2]*4),
                            ("quadrant", pi/2, [3*pi/2]), ("full", 2*pi, [])):
        lo, hi = critical2(arc, gaps, parts=8192)
        intervals[name] = [round(lo, 9), round(hi, 9)]
    u = np.array([1., 0.])
    z = np.array([-2.7, 0.8])
    lo, hi = robust_bounds(u, z, 1., 0.6, 1.6, 2.2)
    return dict(critical_rank2=intervals, cancellation=costs,
                cost_bracket=[round(lo, 12), round(hi, 12)],
                rank_critical=round(joint(W, samples), 9))


def main():
    streams = np.random.SeedSequence(SEED).spawn(10)
    grid_runs = [simulate(d, streams[3*i:3*i+3]) for i, d in enumerate((0., 0.9, 3.5))]
    out = dict(seed=SEED, n_per_depth=N, calibration_rows=M, delta=DELTA,
               columns=["trial_bound_miss", "move", "selected_bound_miss", "harm"],
               cases=grid_runs, misfit=stress(), checks=support_checks(np.random.default_rng(streams[9])))
    if sys.argv[1:] == ["--record"]:
        with PATH.open("xb") as stream:
            stream.write((json.dumps(out, indent=2, allow_nan=False)+"\n").encode())
    elif sys.argv[1:]:
        raise ValueError("expected --record or no options")
    if json.loads(PATH.read_text(encoding="utf-8")) != out:
        raise ArithmeticError("record changed")
    for case in grid_runs:
        print(case["depth_m"], {k: v["counts"] for k, v in case["results"].items()})
    print(out["misfit"])
    print(out["checks"])


if __name__ == "__main__":
    main()
