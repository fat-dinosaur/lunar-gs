"""Geometry-only diagnostics and counterexamples. No image or kernel access."""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations, product
from statistics import median

import numpy as np

from profiles import K, N, TAU, TRAIN, W, check


def overlap(panels):
    band = {}
    for (w, k), p in panels.items():
        a2 = [r["lines"] for r in p["rows"]]
        check(all(lo <= hi for lo, hi in [p["lines"], *a2]), (w, k))
        band[w, k] = p["lines"], [min(x for x, _ in a2), max(y for _, y in a2)]
    out = {}
    for order, pairs in (("128", [(128, 128)]), ("64", [(64, 64)]),
                         ("combined", list(product(W, W)))):
        rows = []
        for cam in (0, 1):
            gaps = []
            for i, j in combinations(K, 2):
                for a, b in pairs:
                    lo, hi = band[a, i][cam]
                    start, stop = band[b, j][cam]
                    check(lo < start, (a, i, b, j, cam))
                    gaps.append((start-hi-1, i, j, a, b, hi, start))
            rows.append(dict(pairs=len(gaps), overlaps=sum(x[0] < 0 for x in gaps),
                             smallest=list(min(gaps)),
                             excluding_neighbours=min(v[0] for v in gaps if v[2]-v[1] > 1)))
        out[order] = {"A1": rows[0], "A2": rows[1]}
    return out


def fold_example():
    # One possible realization of independent binary peaks. No time dependence.
    highs = {-7, -5, -3, -1, 3, 4, 5, 6, 7}
    profiles = [{t: (.60 if t == -6 else (.80 if k in highs else .30)
                     if t == -5 else .10) for t in TAU} for k in K]
    choices = []
    for train in TRAIN:
        scores = {t: median(profiles[i][t] for i in train) for t in TAU}
        choices.append(min(TAU, key=lambda t: (-scores[t], abs(t), t)))

    def shared(i, j):
        return len(set(TRAIN[i]).intersection(TRAIN[j]))

    return dict(high=sorted(highs), selected=choices,
                shared_histogram=dict(sorted(Counter(shared(i, j) for i, j in
                                                      combinations(range(N), 2)).items())),
                adjacent_shared=[shared(i, i+1) for i in range(N-1)])


def interpolate(t):
    """Exact finite interpolation in a shifted DFT basis, tested on a ramp."""
    delta = t[-1] / (N-1)
    freq = 1. / (delta*N)
    err = np.max(np.abs(t - np.arange(N)*delta))
    j = np.arange(-7, 8)
    eta = 2*math.pi*freq*err * math.sqrt(j @ j)
    check(eta < 1, "perturbation too large")
    h = np.exp(2j*math.pi*freq*np.outer(t, j)) / math.sqrt(N)
    carrier = np.exp(2j*math.pi*(45*freq)*t)
    target = 2*t/t[-1] - 1
    weights = np.linalg.solve(h, target / carrier)
    high = np.exp(2j*math.pi*freq*np.outer(t, 45+j)) / math.sqrt(N)
    residual = np.max(np.abs((high @ weights).real - target))
    check(residual < 1e-11, "synthetic ramp interpolation")
    return dict(step_Hz=freq, band_Hz=[38*freq, 52*freq], eta=eta,
                sup_multiplier=math.sqrt(N)/(1-eta),
                ramp_sup_bound=float(np.linalg.norm(weights)),
                ramp_max_error_below_1e_11=bool(residual < 1e-11))


def physical(g, direction):
    centers = g["centers_0m"]
    out, times = {}, []
    for camera in (1, 2):
        timing = g["timing"][camera-1]
        check(timing["pid"] == ("M188670665RC", "M188684964RC")[camera-1],
              "track order")
        v = np.array([c[f"v{camera}"] for c in centers])
        t = (v-v[0]) * (timing["period_us"]*1.e-6)
        check(abs(t[-1]-timing["span_seconds"]) < 1.e-10, "units")
        times.append(t)
        delta = t[-1]/(N-1)
        err = np.max(np.abs(t - np.arange(N)*delta))
        examples = []
        # Under uniform cadence, two frequencies differing by m/delta agree
        # at all centers. Here the discrepancy is bounded for every phase.
        for f in (14, 18, 27, 42, 49, 67, 72):
            multiple = round(f*delta)
            alias = f-multiple/delta
            bound = min(2., 2*math.pi*abs(multiple)*err/delta)
            check(np.max(np.abs(np.exp(2j*math.pi*f*t)-np.exp(2j*math.pi*alias*t)))
                  <= bound + 1.e-11, f)
            examples.append(dict(f=f, order=multiple, signed_fold_Hz=alias,
                                 abs_error_bound_for_amplitude_one=bound))
        out[f"A{camera}"] = dict(pid=timing["pid"], line_us=timing["period_us"],
                                span_s=t[-1], mean_gap_s=delta, mean_rate_Hz=1/delta,
                                nominal_times_s=t.tolist(), max_grid_error_s=err,
                                one_order_bound=2*math.pi*err/delta,
                                frequency_examples=examples, example=interpolate(t))
    v, u = times
    x, y = v-v.mean(), u-u.mean()
    rho = float(x @ y / math.sqrt((x @ x)*(y @ y)))
    scale = float(x @ y / (x @ x))
    out["pair"] = dict(correlation=rho, condition=math.sqrt((1+rho)/(1-rho)),
                       slope_A2_on_A1=scale,
                       max_fit_error_ms=float(np.max(np.abs(y-scale*x))*1000))
    d_e, d_n = direction
    # 'ground' is n.T J2. 'north2/east2' in R171 refer to +2 m.
    out["map"] = dict(direction=direction)
    local = [d_e*c["ground_E_px_m"] + d_n*c["ground_N_px_m"] for c in centers]
    out["map"]["normal_derivative_min_mid_max"] = [min(local), local[7], max(local)]
    for target in ("u", "v", "perp"):
        per_m = [(d_e*c[f"east2_{target}"] + d_n*c[f"north2_{target}"])/2
                 for c in centers]
        if target == "perp":
            # +2 m finite displacement and local derivative need not agree exactly.
            out["map"]["finite_vs_derivative_max_px_m"] = max(
                abs(x-y) for x, y in zip(per_m, local))
            for c in centers:
                for axis in ("east2", "north2"):
                    projection = c[axis+"_u"]*c["normal_u"] + c[axis+"_v"]*c["normal_v"]
                    check(abs(projection-c[axis+"_perp"]) < 1.e-12, "normal projection")
        out["map"][target+"_finite_px_per_m_min_mid_max"] = [min(per_m), per_m[7], max(per_m)]
    mid = centers[7]
    out["map"]["fixed_A1_dU_dV_per_m_h"] = [mid["dU_dh"], mid["dV_dh"]]
    out["map"]["normal_dot_g_at_center"] = (mid["normal_u"]*mid["dU_dh"]
                                            + mid["normal_v"]*mid["dV_dh"])
    return out
