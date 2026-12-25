"""Exploratory E006 audit. How much of the gain accrues only after adding F?"""
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"05_算法代码/src"))
from lunargs.records import (RECORDS, config, read_json, verify_record, write_csv, write_json)

BASES = ("robust", "init_mean", "anchor", "slope_half")
KEYS = ("R", "PM_envelope", "F_extension", "abs_P", "abs_M", "abs_F",
        "PM", "grid_mean", "grid_P", "bias_P", "bias_M", "bias_F")


def parts(row):
    p, m, f = (float(row["e_"+w]) for w in "PMF")
    lo, hi = min(0., p, m), max(0., p, m)
    pair = hi-lo
    extra = max(0., f-hi, lo-f)
    R = np.ptp([0., p, m, f])
    if abs(pair+extra-R) > 1e-12 or abs(float(row["R"])-R) > 2e-10:
        raise ValueError("inconsistent absolute loss")
    maes = [float(row["mae_"+w]) for w in "PMF"]
    return np.array([R, pair, extra, abs(p), abs(m), abs(f), abs(p-m),
                     np.mean(maes), maes[0], p, m, f])


def tabulate():
    folder = RECORDS/"E006"
    verify_record(folder)
    spec = config("E006")
    with (folder/"trials.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = sorted(set(int(r["seed"]) for r in rows))
    cells = [(a, d, l) for a in spec["half_angles_deg"] for d in spec["diameter_m"]
             for l in spec["lights"]]
    table = {(int(r["seed"]), int(r["half_angle_deg"]), int(r["diameter_m"]),
              r["light"], r["method"]): r for r in rows}
    if len(table) != 8192 or len(table) != len(rows) or len(seeds) != 128:
        raise ValueError("denominator")
    primary = read_json(folder/"summary.json")["comparisons"]
    answer, blocks, strata = {}, [], []
    for name in BASES:
        def valid(s):
            return all(table[s, *c, m]["status"] == "ok" for c in cells for m in (name, "curvature"))
        selected = [s for s in seeds if valid(s)]
        if len(selected) != primary[name]["complete"]:
            raise ValueError("wrong blocks")
        a, b = [np.array([[parts(table[s, *c, m]) for c in cells] for s in selected])
                for m in (name, "curvature")]
        delta = b-a
        d = delta.mean(axis=1)
        if abs(d[:, 0].mean()-primary[name]["R_change_m"]["mean"]) > 1.e-10:
            raise ValueError("cross-check against unrounded calculation")
        for i, s in enumerate(selected):
            blocks.append(dict(baseline=name, seed=s, **dict(zip(KEYS, d[i].tolist()))))
        for c, v in zip(cells, delta.mean(axis=0)):
            strata.append(dict(baseline=name, angle=c[0], diameter=c[1], light=c[2],
                               n=len(selected), **dict(zip(KEYS, v.tolist()))))
        means = {k: dict(baseline=float(a[..., i].mean()), candidate=float(b[..., i].mean()),
                         change=float(d[:, i].mean()), reduced=int(np.sum(d[:, i]<0)))
                 for i, k in enumerate(KEYS)}
        answer[name] = dict(complete=len(selected), planned=len(seeds), means=means,
                            R_lower_PM_envelope_higher=int(np.sum((d[:, 0]<0) & (d[:, 1]>0))),
                            grid_lower_P_higher=int(np.sum((d[:, 7]<0) & (d[:, 3]>0))),
                            grid_P_lower_P_higher=int(np.sum((d[:, 8]<0) & (d[:, 3]>0))))
    return answer, blocks, strata


if __name__ == "__main__":
    summary, blocks, strata = tabulate()
    if sys.argv[1:] == ["--write"]:
        write_csv(HERE/"blocks.csv", blocks)
        write_csv(HERE/"strata.csv", strata)
        write_json(HERE/"decomposition.json", summary)
    else:
        import tempfile
        from lunargs.records import close_tree, compare_trials
        close_tree(read_json(HERE/"decomposition.json"), summary)
        with tempfile.TemporaryDirectory() as tmp:
            for f, r in [("blocks.csv", blocks), ("strata.csv", strata)]:
                write_csv(Path(tmp)/f, r)
                compare_trials(HERE/f, Path(tmp)/f)
        print("Four paired comparisons and eight cells per comparison verified")
    for k, v in summary.items():
        print(k, v["complete"], v["grid_lower_P_higher"], v["R_lower_PM_envelope_higher"],
              [round(m["change"], 5) for m in v["means"].values()])
