"""R353. Hand examples, archive checks, alternate edge and scalar photometric calculation."""
import argparse
import csv
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edges import BINS, FB, HERE, VIEWS, X, Y, buckets, case, inventory, need, read, sha, write
from moves import sample_corr, subset


def table(name):
    with (HERE/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    need(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-7), (x, y))


def public():
    for name, script in (("checks.json", "edges.py"), ("photo_checks.json", "moves.py")):
        data = read(HERE/name)
        need(sha(HERE/script) == data.get("code", data.get("script")), script)
        for filename, h in data["tables"].items():
            need(sha(HERE/filename) == h, filename)
    need([int(b.sum()) for b in buckets(np.array([0., -.005, .015]))] == [1, 1, 1, 3],
         "bin boundaries")
    t = np.array([4, 10, 16])
    for s, g in (([0, 9, 16], [4, 10, 17]), ([8, 11, 16], [4, 10, 15])):
        need(np.array_equal(abs(s-t)-abs(g-t), [4, 1, -1]), "two explanations")
    p, q, true = 190., 210., 199.75
    need(abs(p-true) < abs(q-true) and abs(FB/p-FB/true) > abs(FB/q-FB/true), "ranking")
    main = np.ones(4, bool)
    _, _, sel = subset(main, np.array([.5, .6, .6, .6]), np.array([1, 1, 1, 0], bool),
                       np.ones(4), np.array([1.5, 1.25, .76, 3.]))
    need(sel.tolist() == [False, True, False, False], "move boundaries")
    a = np.arange(7*10, dtype=float).reshape(7, 10)
    vl = np.ones_like(a, bool)
    vr = vl.copy()
    vr[:, 9] = False
    y = np.array([3])
    x = np.array([6])
    # Right support [2,8] for disparity 1. Only a fractional shift needs column 9.
    z, miss, flat = sample_corr((a, a, vl, vr), y, x, np.array([1.]))
    close(z[0], 1.)
    need(miss == flat == 0, "integer")
    for right, d, reason in ((a, .5, (1, 0)), (a*0, 1., (0, 1)), (a, 4., (1, 0))):
        z, miss, flat = sample_corr((a, right, vl, vr), y, x, np.array([d]))
        need(np.isnan(z[0]) and reason == (miss, flat), "support and flat")
    for row in table("edges"):
        n = int(row["n"])
        need(sum(int(row[k]) for k in ("win", "tie", "lose")) == n, "paired")
        need(sum(int(row[k]) for k in ("missing", "shrink", "same", "grow")) == n, "amplitude")
        if not n:
            need(not row["capped_mm"] and not row["share"], "undefined")
    for row in table("moves"):
        n = int(row["selected"])
        for v in ("d_px", "z_mm"):
            need(sum(int(row[v+"_"+k]) for k in ("win", "tie", "lose")) == n, "wins")
    print("public checks OK")


def direct(pair, y, x, d):
    left, right, vl, vr = pair
    h, w = left.shape
    col = x-d
    j = math.floor(col)
    a = col-j
    if not (3 <= y < h-3 and 3 <= x < w-3 and j >= 3 and j+3+(a > 0) < w):
        return [math.nan, math.nan]
    l, r = [], []
    for v in range(y-3, y+4):
        for o in range(-3, 4):
            u = j+o
            if not (vl[v, x+o] and vr[v, u] and (not a or vr[v, u+1])):
                return [math.nan, math.nan]
            l.append(float(left[v, x+o]))
            r.append((float(right[v, u]), float(right[v, u+int(a > 0)])))
    values = []
    for func in (float, lambda x: math.sqrt(x/4095.)):
        old = list(map(func, l))
        new = [(1-a)*func(b)+a*func(c) for b, c in r]
        values.append(statistics.correlation(old, new)
                      if max(old) > min(old) and max(new) > min(new) else math.nan)
    return values


def movements(item, counts, photo):
    g, ok, _ = item["maps"]["G"]
    i, j = np.nonzero(item["main"] & (item["w"] > .5) & ok)
    d0 = item["d0"][i, j]
    dg = FB/g[i, j]
    keep = abs(d0-dg) >= .25
    need(keep.sum() == int(counts["selected"]), "source")
    for label, t, s, z in (("d_px", item["t"][i, j], d0, dg),
                            ("z_mm", item["z"][i, j], FB/d0, g[i, j])):
        # Sign of difference of squared residuals from the exact midpoint.
        sign = ((s-z)*(s+z-2*t))[keep]
        need((sign > 0).sum() == int(counts[label+"_win"]) and
             (sign < 0).sum() == int(counts[label+"_lose"]), "direct wins")
    answers = []
    for u in np.flatnonzero(keep):
        y, x = int(Y[i[u], 0]), int(X[0, j[u]])
        answers.append([direct(item["pair"], y, x, float(d)) for d in (d0[u], dg[u])])
    a = np.asarray(answers).reshape(-1, 2, 2)
    for k, label in enumerate(("DN", "sqrt")):
        row = photo[item["name"], label]
        valid = np.isfinite(a[:, :, k]).all(axis=1)
        diff = a[valid, 1, k]-a[valid, 0, k]
        need(valid.sum() == int(row["both"]) and (diff > 0).sum() == int(row["up"]) and
             (diff < 0).sum() == int(row["down"]), "scalar ZNCC")
        if diff.size:
            close(diff.mean(), row["mean_change"])
            close(np.median(diff), row["median_change"])
            close(a[valid, 0, k].mean(), row["old_mean"])
            close(a[valid, 1, k].mean(), row["g_mean"])
    return len(a)


def decomposition(item, ref):
    # Compute from point residual differences, with edge addresses as explicit index pairs.
    name = item["name"]
    y, x = np.nonzero(item["fine"] & np.roll(item["fine"], -4, axis=1))
    y, x = y[x+4 < item["fine"].shape[1]], x[x+4 < item["fine"].shape[1]]
    def delta(a):
        return a[y, x+4]-a[y, x]
    true = delta(item["z"])
    for m, (z, ok, _) in item["maps"].items():
        answered = ok[y, x] & ok[y, x+4]
        cost = np.where(answered, np.minimum(1., abs(delta(z-item["z"]))), 1.)
        for k, mask in zip(BINS, buckets(true), strict=True):
            a = ref[name, m, k]
            close(1000*cost[mask].sum(), a["capped_sum_mm"])
            need(int(a["n"]) == mask.sum(), "bin")
        if m == "SGBM":
            base = cost
        if m == "G":
            gain = base-cost
            valid = answered
    change = abs(delta(item["maps"]["G"][0]))-abs(delta(item["maps"]["SGBM"][0]))
    out = []
    for k, mask in zip(BINS, buckets(true), strict=True):
        a = dict(view=name, bin=k, n=int(mask.sum()))
        parts = dict(shrink=valid & (change < 0), same=valid & (change == 0),
                     grow=valid & (change > 0), missing=~valid)
        for group, g in parts.items():
            a[group+"_n"] = int((mask & g).sum())
            a[group+"_net_mm"] = 1000*float(gain[mask & g].sum())
        close(sum(a[key+"_net_mm"] for key in parts), ref[name, "G", k]["gain_sum_mm"])
        out.append(a)
    return out


def replay(args):
    lock, _ = inventory(args.run)
    ref = {(r["view"], r["method"], r["bin"]): r for r in table("edges")}
    counts = {r["view"]: r for r in table("moves")}
    photo = {(r["view"], r["scale"]): r for r in table("correlation")}
    results, tally = [], 0
    for v in VIEWS:
        item = case(args.run, args.polar, lock, v)
        results.extend(decomposition(item, ref))
        tally += movements(item, counts[v], photo)
        del item
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/"amplitude.csv", results)
    print("directly verified", len(ref), "edge rows and", tally, "changed addresses")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("polar", "run", "out"):
        ap.add_argument("--"+k, type=Path)
    args = ap.parse_args()
    public()
    if any(vars(args).values()):
        need(all(vars(args).values()), "supply all paths")
        replay(args)
