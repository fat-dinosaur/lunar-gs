"""Independent E041 readout. No training code, precomputed labels or trace input."""

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np


SEEDS = range(41001, 41005)
ARMS = ((0, -0.6), (0, 0), (0, 0.6), (0, 1.2),
        (1.2, 0), (1.2, 0.6), (1.2, 1.2), (1.2, 1.8))
MODES = ("free", "fixed")
STEPS = (0, 1, 10, 40, 80, 160)
GATES = {0: 0.05, 1: -0.02, 2: 0.05, 5: 0.05, 6: -0.02, 7: 0.05}
Y, X = np.indices((96, 128))
D2 = (2 * X - 159) ** 2 + (2 * Y - 95) ** 2
T = np.maximum(1 - D2 / 1024, 0) ** 2
W = (X >= 40) & (X < 120) & (Y >= 8) & (Y < 88)
C = W & (D2 <= 64)
R = W & (100 * D2 >= 121 * 1024) & (400 * D2 <= 729 * 1024)
L = W & (D2 <= 1024)
ZONES = dict(core=C, ring=R, window=W, local=L)


def array(a, shape=X.shape):
    if a.shape != shape or a.dtype.kind != "f":
        raise ValueError((a.shape, a.dtype, shape))
    return a.astype(np.float64)


def valid(z, a):
    return np.isfinite(z) & np.isfinite(a) & (a >= 0.1)


def mean(f, region):
    return math.fsum(f[region]) / region.sum().item() if region.any() else math.nan


def contrast(f, use):
    return mean(f, use & C) - mean(f, use & R)


def evaluate(z, amplitude, use):
    counts = {k: int((m & use).sum()) for k, m in ZONES.items()}
    passed = all(10 * counts[k] >= 9 * ZONES[k].sum() for k in ("core", "ring", "window"))
    truth = 30 + amplitude * T
    ref = contrast(truth, use)
    d = contrast(z, use)
    err = abs(z - truth)
    return dict(**counts, supported=passed, core_z=mean(z, use & C),
                ring_z=mean(z, use & R), depth=d, ref=ref, error=abs(d - ref),
                mae=mean(err, use & W), local_mae=mean(err, use & L))


def uv(p, b=0):
    return (96 * (p[..., 0] - b) / p[..., 2] + 63.5,
            96 * p[..., 1] / p[..., 2] + 47.5)


def project(p, p0, initial):
    if not np.isfinite(p).all() or not (p[..., 2] > 0).all():
        raise ValueError("Invalid center")
    u, v = uv(p)
    r, s = uv(p, 10)
    z0 = 30 + initial * T
    x0, y0 = uv(p0)
    pe = np.hypot(x0 - X, y0 - Y).max()
    ze = abs(z0 - p0[..., 2]).max()
    re = abs(r - (u - 960 / p[..., 2])).max()
    if pe > 1e-4 or ze > 1e-5 or re > 1e-10 or not np.array_equal(v, s):
        raise ValueError((pe, ze, re))
    left = np.hypot(u - x0, v - y0)
    right = np.hypot(r - uv(p0, 10)[0], v - y0)
    move = np.linalg.norm(p - p0, axis=-1)
    return dict(initial_px=pe, initial_z=ze, right_identity_px=re,
                moved=int((move > 0).sum()), max_move=move.max(),
                window_move=mean(move, W), max_left_px=left.max(),
                max_right_px=right.max(), center_depth=contrast(p[..., 2], W),
                center_delta=contrast(p[..., 2] - p0[..., 2], W))


def inverse_witness():
    # True endmember a=1.2. For 0 <= r <= 1, max r(1-r²) = 2 / (3 sqrt(3)).
    k = 960 * 1.2 * 4 * 2 / (30**2 * 16 * 3 * math.sqrt(3))
    x, y = np.meshgrid(np.arange(-0.5, 128, 0.5), np.arange(-0.5, 96, 0.5))

    def disp(u):
        t = np.maximum(1 - ((u - 79.5)**2 + (y - 47.5)**2) / 256, 0)**2
        return 960 / (30 + 1.2 * t)

    # Monotone inverse by bisection, independent of the generator.
    lo, hi = x + 30, x + 33
    for _ in range(52):
        u = (lo + hi) / 2
        go_up = u - disp(u) < x
        lo = np.where(go_up, u, lo)
        hi = np.where(go_up, hi, u)
    return dict(k=k, lower=1-k, n=x.size, max_residual_px=abs(u - disp(u) - x).max())


def read_one(path, seed, i, mode, states, rows, checks):
    truth, initial = ARMS[i]
    with np.load(path, allow_pickle=False) as raw:
        h = array(raw["history_160"], (161,))
        if not np.isfinite(h).all() or not (h > 0).all():
            raise ValueError("MSE " + path.name)
        p0 = array(raw["pos_0"], X.shape + (3,))
        check = dict(seed=seed, arm=i, mode=mode, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     mse0=h[0], mse160=h[-1], loss_increases=int((np.diff(h) > 0).sum()),
                     grad_dot_step=None, grad_norm=None)
        if mode == "free":
            g = array(raw["grad_z_0"])
            if not np.isfinite(g).all():
                raise ValueError("Non-finite gradient")
            check.update(grad_norm=np.linalg.norm(g),
                         grad_dot_step=(g * (raw["pos_1"][..., 2] - p0[..., 2])).sum())
        checks.append(check)
        for t in STEPS:
            z, a, harmonic = (array(raw[f"{name}_{t}"]) for name in ("z", "a", "harmonic"))
            p = array(raw[f"pos_{t}"], X.shape + (3,))
            mask = valid(z, a)
            if mode == "fixed" and not np.array_equal(p, p0):
                raise ValueError("Frozen centers changed")
            if (not np.isfinite(a).all() or a.min() < -1e-6 or a.max() > 1+1e-6
                    or not np.isfinite(harmonic[mask]).all()
                    or not (z[mask] > 0).all() or not (harmonic[mask] > 0).all()):
                raise ValueError("Invalid alpha or supported depth")
            states[i, mode, t] = (z, mask, p0 if t == 0 else None, a if t == 0 else None)
            rows.append(dict(seed=seed, arm=i, mode=mode, step=t, truth=truth, initial=initial,
                             mse=h[t], psnr=-10 * math.log10(h[t]), alpha_min=a.min(),
                             alpha_max=a.max(), invalid=int((~mask).sum()),
                             max_h_minus_z=np.max((harmonic-z)[mask], initial=-math.inf),
                             **evaluate(z, truth, mask), **project(p, p0, initial)))


def compare_initial(states):
    deltas = []
    for first, second in ((i, i) for i in range(8)):
        pair = states[first, "free", 0], states[second, "fixed", 0]
        deltas.extend(abs(pair[0][k]-pair[1][k]).max() for k in (0, 2, 3))
        if not np.array_equal(pair[0][1], pair[1][1]):
            raise ValueError("Initial support differs")
    for a, b in ((1, 4), (2, 5), (3, 6)):
        left, right = states[a, "free", 0], states[b, "free", 0]
        deltas.extend(abs(left[k] - right[k]).max() for k in (0, 2, 3))
    return max(deltas)


def jointly(states, indices):
    return np.logical_and.reduce([states[k][1] for k in indices])


def passed(i, improvement, available):
    return available and improvement >= GATES[i] if i in GATES else None


def score(seed, states, results, common):
    strict = jointly(states, states)
    for i in range(8):
        paired = jointly(states, product([i], MODES, [0, 160]))
        for mode in MODES:
            for scope, mask in (("paired", paired), ("strict", strict), ("own", None)):
                pair = []
                for t in (0, 160):
                    z, own = states[i, mode, t][:2]
                    pair.append(evaluate(z, ARMS[i][0], own if mask is None else mask))
                before, after = pair
                ok = before["supported"] and after["supported"]
                imp = before["error"] - after["error"]
                results.append(dict(seed=seed, mode=mode, arm=i, scope=scope, available=ok,
                                    passed=passed(i, imp, ok), gain=imp, depth0=before["depth"],
                                    depth160=after["depth"], error0=before["error"],
                                    error160=after["error"], **{
                                        k: min(before[k], after[k]) for k in ZONES}))
    for i, j in ((1, 4), (2, 5), (3, 6)):
        mask = jointly(states, product([i, j], MODES, [0, 160]))
        for mode in MODES:
            d = [contrast(states[k, mode, t][0], mask)
                 for k, t in product((i, j), (0, 160))]
            common.append(dict(seed=seed, mode=mode, initial=ARMS[i][1],
                               available=evaluate(states[i, mode, 0][0], 0, mask)["supported"],
                               flat_change=d[1]-d[0], pit_change=d[3]-d[2],
                               response=(d[3]-d[2])-(d[1]-d[0]), target=1.2 * contrast(T, mask)))


def aggregate(results, mode, scope):
    rows = [r for r in results if r["scope"] == scope and r["mode"] == mode]
    if len(rows) != 32 or len({(r["seed"], r["arm"]) for r in rows}) != 32:
        raise ValueError("Incomplete denominator")
    parts = {i: [r["seed"] for r in rows if r["arm"] == i and r["passed"]] for i in GATES}
    wins = [s for s in SEEDS if all(s in part for part in parts.values())]
    loo = [len(wins) - (s in wins) for s in SEEDS]
    return dict(mode=mode, scope=scope, wins=wins, denominator=4,
                leave_one_counts=loo, leave_one_denominator=3, by_arm=parts)


def main(base, out):
    frames, checks, results, common, equal = [], [], [], [], []
    for s in SEEDS:
        states = {}
        for i, mode in product(range(8), MODES):
            read_one(base / f"{s}-{i}-{mode}" / "state.npz", s, i, mode, states, frames, checks)
        equal.append(float(compare_initial(states)))
        score(s, states, results, common)
    summary = dict(zones={k: int(v.sum()) for k, v in ZONES.items()}, inverse=inverse_witness(),
                   largest_initial_difference=equal,
                   gates=[aggregate(results, m, p) for m, p in product(MODES, ("paired", "strict", "own"))])
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("frames", frames), ("checks", checks), ("pairs", results), ("common", common)):
        with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report + "\n", encoding="utf8", newline="\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.batch, args.out)
