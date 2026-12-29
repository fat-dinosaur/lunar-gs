"""Scalar audit and post-score examination of the fixed witness admission price."""
from collections import defaultdict
from math import fsum

import numpy as np

from scenes import examples
from storage import ARMS, AUX, CACHE, HERE, peak, publish, read, signature


def mean(items):
    return fsum(items)/len(items) if items else None


def stats(samples):
    # Each item is (disparity, seed, signed error, unsigned seed error, depth error).
    bad = fixed = lost = changed = nearer = fine_lost = fine_bad = within = 0
    e, z, ef, zf = [], [], [], []
    for d, seed, signed, start, depth in samples:
        err = abs(signed)
        e.append(err)
        z.append(depth)
        bad += err > 1
        within += err <= .5
        fixed += start > 1 and err <= 1
        lost += start <= 1 and err > 1
        changed += seed != d
        nearer += d > seed
        if start <= .5:
            ef.append(err)
            zf.append(depth)
            fine_lost += err > .5
            fine_bad += err > 1
    return dict(n=len(e), mae_px=mean(e), mae_m=mean(z), bad=bad, fixed=fixed, lost=lost,
                changed=changed, nearer=nearer, fine_n=len(ef), fine_lost=fine_lost,
                fine_bad=fine_bad, fine_px=mean(ef), fine_m=mean(zf), within_half=within)


def match(ref, key, value):
    if isinstance(value, float):
        assert abs(float(ref[key])-value) <= 5.01e-11, (ref, key, value)
    else:
        assert ref[key] == ("" if value is None else str(value)), (ref, key, value)


def audit_scores(suite, points):
    scores = [r for r in read(HERE / "scores.csv") if r["suite"] == suite]
    n = max(int(i) for i, _ in points) + 1
    results = {}
    assert len(scores) == (n+1)*5*len(ARMS)
    for ref in scores:
        scene, area, arm = (ref[k] for k in ("scene", "area", "arm"))
        idx = range(n) if scene == "pool" else [int(scene)]
        p = [sample[arm] for i in idx for sample in points[i, area]]
        got = stats(p)
        results[scene, area, arm] = got
        for k, x in got.items():
            match(ref, k, x)
    assert len(results) == len(scores)
    for row in read(HERE / "gates.csv"):
        if row["suite"] != suite:
            continue
        a = row["arm"]
        ref, new = (results["pool", "all", x] for x in ("none", a))
        ratio = results["pool", "one", a]["mae_px"]/results["pool", "one", "none"]["mae_px"]
        delta = new["fine_px"]-ref["fine_px"]
        bad = new["bad"]-ref["bad"]
        wins = sum(results[str(i), "one", a]["mae_px"] < results[str(i), "one", "none"]["mae_px"]
                   for i in range(2, n))
        match(row, "one_ratio", ratio)
        match(row, "fine_delta_px", delta)
        match(row, "bad_delta", bad)
        match(row, "wins", wins)
        match(row, "passed", int(ratio <= .90 and bad < 0 and delta <= .02 and wins >= n-3))
    print(suite, "verified", len(scores), "score rows and", len(ARMS), "gates", flush=True)


def audit_pairs(suite, points):
    counts = defaultdict(lambda: [0]*7)
    for (_, area), group in points.items():
        for p in group:
            agree = all(abs(p[a][0]-p["none"][0]) <= .5 for a in ("left", "right"))
            start = p["none"][2]
            state = ("near" if start > 1 else "far" if start < -1 else
                     "fine" if abs(start) <= .5 else "middle")
            r, w, f, g = [abs(p[k][2]) <= 1 for k in ("reverse", "witness", "free", "guard")]
            for category in ("all", state):
                for condition in ("all", "yes" if agree else "no"):
                    tally = counts[area, category, condition]
                    tally[0] += 1
                    tally[1 + int(not w) + 2*int(not r)] += 1
                    tally[5] += r and not w and f
                    tally[6] += w and not r and g
    for row in read(HERE / "pairs.csv"):
        if row["suite"] != suite:
            continue
        fields = ("n", "both_good", "only_reverse_good", "only_witness_good", "both_bad",
                  "free_rescues_reverse_good", "guard_rescues_witness_good")
        for k, x in zip(fields, counts[row["area"], row["seed"], row["agree"]], strict=True):
            match(row, k, x)


def record(suite, scene, at, group):
    out = dict(suite=suite, scene=scene, subset=at, n=len(group))
    for k in ("path", "fee", "support", "competing", "repaired"):
        out[k] = sum(name == k for name, _, _ in group)
    out["near_tie"] = sum(tied for _, tied, _ in group)
    out["competitor_nearer"] = sum(near for _, _, near in group)
    assert sum(out[k] for k in ("path", "fee", "support", "competing", "repaired")) == len(group)
    return out


def inspect(suite, seals, selected):
    points = defaultdict(list)
    counter = defaultdict(list)
    relax = defaultdict(list)
    choices = []
    for i, key, _, p, truth, _ in examples(suite):
        fb = float(p[0])*float(p[1])
        with np.load(CACHE / "out" / f"{key}.npz", allow_pickle=False) as z:
            data = dict(z)
        assert signature(data, ARMS+AUX) == seals.pop(key)
        with np.load(CACHE / "terms" / f"{key}.npz", allow_pickle=False) as z:
            t = dict(z)
        for v in range(4, 52):
            for u in range(18, 86):
                y = float(truth["disparity"][v, u])
                seed = float(data["none"][v, u])
                sample = {}
                for a in ARMS:
                    d = float(data[a][v, u])
                    sample[a] = d, seed, d-y, abs(seed-y), abs(fb/d - fb/y)
                count = sum(map(int, truth["visible"][:, v, u]))
                if count == 1:
                    q = float(t["q"][v, u])
                    side = t["side"][v, u].tolist()
                    for c in (.003, 0.):
                        for far in (True, False):
                            value = abs(seed-y)
                            for j, unary in enumerate(side):
                                d = 2+j/2
                                if (d < seed or not far) and unary+c < q+1.e-12:
                                    value = min(value, abs(d-y))
                            for scene in (str(i), "pool"):
                                relax[scene, c, far].append(value)
                points[i, ("neither", "one", "both")[count]].append(sample)
                points[i, "all"].append(sample)
                if truth["edge"][v, u]:
                    points[i, "edge"].append(sample)
                probe = (suite, i, v, u) in selected
                if not probe and not (count == 1 and seed-y > 1):
                    continue
                acceptable = [j for j in range(25) if abs(2+j/2-y) <= 1]
                q = float(t["q"][v, u])
                b = min(float(t["side"][v, u, j]) for j in acceptable)
                price = min(float(t["price"][v, u, j]) for j in acceptable)
                win, cost = (float(t[k][v, u]) for k in ("winner", "best"))
                assert b + .003 <= price and cost <= price
                if probe:
                    choices.append(dict(suite=suite, scene=i, v=v, u=u, q=q, b=b,
                                        b_plus_fee=b+.003, good_price=price, best=cost, label=win))
                if not (count == 1 and seed-y > 1):
                    continue
                fixed = abs(sample["witness"][2]) <= 1
                if b >= q:
                    name = "path"
                elif b+.003 >= q:
                    name = "fee"
                elif price >= q:
                    name = "support"
                elif fixed:
                    name = "repaired"
                else:
                    assert abs(win-y) > 1
                    name = "competing"
                assert fixed == (name == "repaired")
                tie = min(abs(b-q), abs(b+.003-q), abs(price-q)) <= 1.e-12
                item = name, tie, name == "competing" and win > seed
                for scene in (i, "pool"):
                    counter[scene, "near"].append(item)
                    if not fixed:
                        counter[scene, "miss"].append(item)
                        if abs(sample["reverse"][2]) <= 1:
                            counter[scene, "rescued"].append(item)
    audit_scores(suite, points)
    audit_pairs(suite, points)
    for row in read(HERE / "bounds.csv"):
        if row["suite"] == suite:
            values = relax.pop((row["scene"], float(row["fee"]), bool(int(row["far_only"]))))
            match(row, "min_px", mean(values))
            match(row, "min_bad", sum(x > 1 for x in values))
    assert not relax
    n = max(k for k, _ in points) + 1
    return [record(suite, i, label, counter[i, label]) for i in [*range(2, n), "pool"]
            for label in ("near", "miss", "rescued")], choices


def main():
    seals = {s["input_sha"]: s["output_sha"] for s in read(HERE / "seals.csv")}
    selected = {(r["suite"], int(r["scene"]), int(r["v"]), int(r["u"]))
                for r in read(HERE / "examples.csv")}
    rows, costs = [], []
    for suite in ("R273", "R286"):
        counts, details = inspect(suite, seals, selected)
        rows.extend(counts)
        costs.extend(details)
    assert not seals and len(costs) == len(selected)
    publish("admission.csv", rows)
    publish("prices.csv", costs)
    peak()


if __name__ == "__main__":
    main()
