"""Lightweight independent recount from the emitted tables and public A base only."""
from collections import Counter
import csv
import json
from math import fsum, isclose, sqrt
from pathlib import Path

D = Path(__file__).resolve().parent
K = ("group", "law", "rotate", "noise", "world")
MODELS = ("splat", "tangent", "transport", "ray_light")
OLD = ("splat", "transport", "ray_light", "zero", "corr", "height_geom", "height", "splat_geom")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get(name):
    return json.loads((D/name).read_text(encoding="utf-8"))


def require(condition, name):
    if not condition:
        raise ValueError(name)


def average(a):
    return fsum(a)/len(a)


def check():
    base = rows(D.parents[1]/"06_实验与结果/records/E029/A.csv")
    src = {tuple(r[k] for k in K)+(r["method"],): r for r in base if r["variant"] == "base"}
    table = rows(D/"predictions.csv")
    summary = get("summary.json")
    roster = {tuple(r[k] for k in K) for r in table}
    require(len(roster) == len(table) == 192 and
            set(src) == {k+(m,) for k in roster for m in OLD}, "A roster")
    for r in table:
        key = tuple(r[k] for k in K)
        for m in OLD:
            h = src[key+(m,)]
            require(abs(float(r[m+"_depth"])-float(h["depth"])) <= 1.e-9, "depth")
            if m in MODELS:
                require(r[m+"_index"] == h["index"] and r[m+"_edge"] == h["edge"], "discrete")
        for m in MODELS:
            k = int(r[m+"_index"])
            require(abs(-1.+k/8.-float(r[m+"_depth"])) <= .06250000001 and
                    int(r[m+"_edge"]) == int(k in (0, 32)), "grid")
        require((r["world"] == "P") == (float(r["truth_m"]) > 0.), "world")
    for w in "PMF":
        sub = [r for r in table if r["world"] == w]
        dist = [[abs(float(r[m+"_depth"])-float(r["truth_m"])) for r in sub] for m in MODELS]
        target = summary["details"][w]
        means = [average(x) for x in dist]
        require(len(sub) == 64 and all(abs(a-b)<1.e-12 for a,b in
                                       zip(means, target["mae_m"], strict=True)), "MAE")
        for i in range(3):
            sign = Counter(1 if a>b+1.e-9 else -1 if b>a+1.e-9 else 0
                           for a,b in zip(dist[i],dist[i+1],strict=True))
            item = target["comparisons"][MODELS[i]+"_to_"+MODELS[i+1]]
            require(item["wtl"] == [sign[k] for k in (1,0,-1)], "paired counts")
            require(abs(target["net_mm"][i]-1000*(means[i]-means[i+1])) < 1.e-9, "net")
        print(w, "MAE mm", [round(1000*t, 6) for t in means],
              "T-C net mm per group", [round(v["net_mm"][1], 5) for v in target["groups"]])
        if w in "MF":
            require(all(r[m+"_index"] == "8" for m in MODELS for r in sub), "flat winners")
        if w == "P":
            for law in ("lambert", "ls"):
                for rotate in ("0", "1"):
                    ids = [k for k, r in enumerate(sub) if r["law"] == law and r["rotate"] == rotate]
                    require(len(ids) == 16, "stratum")
                    a, b, c = [average([1000*d[k] for k in ids]) for d in dist[:3]]
                    count = sum(dist[1][k]-dist[2][k] > 1.e-9 for k in ids)
                    print(law, rotate, "S-T, T-C mm", round(a-b, 6), round(b-c, 6),
                          "C wins", count, "net share", round((b-c)/(means[1]-means[2])/4000, 5))
            for k, r in enumerate(sub):
                a, b, c = [d[k] for d in dist[:3]]
                if (a-b)*(a-c) < 0 and min(abs(a-b), abs(a-c)) > 1.e-9:
                    print("P reversal", [r[key] for key in K], [round(z*1000, 5) for z in (a,b,c)])
    loc = rows(D/"locations.csv")
    require(len(loc) == 528 and {(int(r["group"]), int(r["view"]), int(r["index"])) for r in loc}
            == {(g, v, j) for g in range(8) for v in (1, 2) for j in range(33)}, "locations")
    for m in MODELS[:3]:
        field = ("center" if m == "splat" else m)+"_rms"
        rms = sqrt(average([float(r[field])**2 for r in loc]))
        require(isclose(rms, summary["localization"]["all"][m]["rms_m"], rel_tol=1.e-12), "RMS")
    timing = get("timing.json")
    for m, runs in timing["runs"].items():
        require(len(runs) == 3 and all(min(r) > 0 and r[0] >= fsum(r[1:]) for r in runs), "timers")
        print(m, "min/median s", [round(v[0], 5) for v in sorted(runs)[:2]])
    print("passed", len(src), "archive rows,", len(table), "inputs,", len(loc), "camera-depth rows")


if __name__ == "__main__":
    check()
