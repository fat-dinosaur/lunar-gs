"""Reconstruct E043 decisions from the independent tables. Only Python stdlib is needed."""
import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import fmean

ARMS = ("N", "R", "N2", "M")
SERIES = {"new": range(43001, 43009), "old": range(41001, 41005)}
FIELDS = ("identity", "moving", "nearest", "N", "R")


def load(folder):
    rows = {}
    with (folder / "states.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = int(row.pop("seed")), int(row.pop("case")), row.pop("arm")
            row.pop("sha256")
            data = {k: float(v) for k, v in row.items()}
            if key in rows or not all(map(math.isfinite, data.values())):
                raise ValueError(key)
            rows[key] = data
    seeds = [s for group in SERIES.values() for s in group]
    if set(rows) != set(product(seeds, range(6), ARMS)):
        raise ValueError("Wrong denominator")
    checks = json.loads((folder / "support.json").read_text(encoding="utf-8"))
    for seed in seeds:
        c = checks[str(seed)]
        if not c["supported"] or [c[k] for k in ("core", "ring", "window", "local")] != [52, 500, 6400, 1468]:
            raise ValueError(f"Coverage changed in {seed}")
    for key, row in rows.items():
        for view in ("start", "reverse_start", "N", "R"):
            weighted = sum(n * row[f"{view}_{k}"] for k, n in
                           (("disk", 812), ("band", 656), ("bg", 4932))) / 6400
            if abs(weighted-row[f"{view}_window"]) > 1e-12:
                raise ValueError(f"Inconsistent MAE in {key}")
    return rows


def passing(row, i):
    return abs(row["start"]) - abs(row["N"]) >= (-0.02 if i % 3 == 1 else 0.05)


def pair(rows, seed, world, arm, field):
    lo, c, hi = (rows[seed, 3*world+j, arm][field] for j in range(3))
    b, h = (hi+lo)/2, (hi-lo)/2
    d = abs(hi)-abs(lo)
    if abs(d - 2*math.copysign(1, h)*max(-abs(h), min(b, abs(h)))) > 1e-12:
        raise ValueError("Clipping identity failed")
    return dict(D=d, shifted=abs(hi-c)-abs(lo-c), b=b, h=h, c=c)


def compare(rows, seeds, world, field, metric):
    by_seed = []
    for seed in seeds:
        values = {arm: pair(rows, seed, world, arm, field)[metric] for arm in ARMS}
        by_seed.append(dict(seed=seed, **values, diff=values["N"]-values["R"],
                            noise=abs(values["N"]-values["N2"])))
    means, ranges = {}, {}
    for column in (*ARMS, "diff", "noise"):
        vals = [r[column] for r in by_seed]
        means[column] = fmean(vals)
        deleted = [fmean(vals[:j] + vals[j+1:]) for j in range(len(vals))]
        ranges[column] = (min(deleted), max(deleted))
    signs = sum(r["N"] > 0 > r["R"] for r in by_seed)
    strong = (means["N"] > 0 > means["R"] and signs >= 7 and means["diff"] > 0.05
              and means["diff"] > 3*means["noise"]) if len(by_seed) == 8 else None
    return means, signs, strong, ranges, by_seed


def secondary(rows, group, arm):
    biased = [rows[s, i, arm] for s in group for i in (0, 2, 3, 5)]
    changes = [fmean(r["N_"+k]-r["start_"+k] for r in biased)
               for k in ("disk", "band", "bg", "window")]
    print("  biased: error, MAE changes (m), worse windows / total",
          fmean(abs(r["N"]) for r in biased), changes,
          sum(r["N_window"] > r["start_window"] for r in biased), len(biased))
    for s in group:
        for i in range(6):
            r = rows[s, i, arm]
            if not passing(r, i):
                print("  failed: seed case error increase (m)", s, i, abs(r["N"])-abs(r["start"]))


def sensitivity(rows, group, world):
    def values(arm, field, name="D"):
        return [pair(rows, s, world, arm, field)[name] for s in group]

    print("world", world)
    for arm in ("N", "R"):
        print("  R minus N readout of D (m) after training", arm,
              fmean(values(arm, "R"))-fmean(values(arm, "N")))
    dn, dr = values("N", "N"), values("R", "R")
    print("  own readout: signs, gap (m)", sum(a > 0 > b for a, b in zip(dn, dr)), fmean(dn)-fmean(dr))
    diffs = [a-b for a, b in zip(values("N", "identity", "h"), values("R", "identity", "h"))]
    print("  h_N minus h_R (m): min, max, positive count", min(diffs), max(diffs), sum(d > 0 for d in diffs))
    for field, metric in (("identity", "shifted"), ("N", "D"), ("R", "D")):
        cases = compare(rows, group, world, field, metric)[-1]
        print("  failed signs", field, metric, [(c["seed"], c["N"], c["R"])
                                                  for c in cases if not c["N"] > 0 > c["R"]])


def report(rows):
    print("group world field statistic | D_N D_R D_N2 D_M gap noise (m) | paired strong")
    for label, group in SERIES.items():
        for world, field, metric in product((0, 1), FIELDS, ("D", "shifted")):
            means, signs, passed, ranges, cases = compare(rows, group, world, field, metric)
            print(label, world, field, metric, "|", *(f"{v:.7f}" for v in means.values()),
                  "|", signs, passed)
            if field == "identity" and metric == "D":
                print("  leave one out:", {k: tuple(round(v, 7) for v in x)
                                           for k, x in ranges.items()})
                for case in cases:
                    print(" ", case["seed"], *(f"{case[k]:.7f}" for k in means))
        for world in (0, 1):
            sensitivity(rows, group, world)
        for arm in ARMS:
            keep = [s for s in group if all(passing(rows[s, i, arm], i) for i in range(6))]
            print(label, arm, "joint N success:", len(keep), keep)
            secondary(rows, group, arm)
            print("  correct flat window MAE (m):", fmean(rows[s, 1, arm]["N_window"] for s in group))
            for i in (0, 2, 3, 5):
                vals = [rows[s, i, arm] for s in group]
                print("  case", i, "mean absolute N contrast error, MAE change disk/band/bg/window (m):",
                      *(f"{v:.7f}" for v in [fmean(abs(r["N"]) for r in vals)] +
                        [fmean(r["N_"+z]-r["start_"+z] for r in vals)
                         for z in ("disk", "band", "bg", "window")]))
            for world in (0, 1):
                pairs = [pair(rows, s, world, arm, "identity") for s in group]
                print(" ", world, "mean b,h,c (m):",
                      *(f"{fmean(p[k] for p in pairs):.7f}" for k in ("b", "h", "c")),
                      "h>|b|:", sum(p["h"] > abs(p["b"]) for p in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent)
    report(load(parser.parse_args().folder))
