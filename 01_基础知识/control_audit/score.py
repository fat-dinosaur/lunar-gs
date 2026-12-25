"""Fit-only one-parameter sensitivity study. Replay sealed heights before admitting reference reads."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import guard as g
from predict import run, NODATA

E, N = np.meshgrid(np.arange(-15., 16.), np.arange(-15., 16.))
MODES = ["disc", "center", "gauss", "east", "west", "north", "south"]


def average(tile, d, name):
    if .75*d > 5:
        return None
    x, y = {"east": (10, 0), "west": (-10, 0), "north": (0, 10), "south": (0, -10)}.get(name, (0, 0))
    r = np.hypot(E-x, N-y)
    inside = r <= {"gauss": .75*d, "center": 0}.get(name, .5*d)
    if (tile[inside] == NODATA).any():
        return None
    weight = np.exp(-.5*(r[inside]/(.25*d))**2) if name == "gauss" else None
    return float(np.average(tile[inside]/2., weights=weight))


def evaluate(inp, pb, catalog, surfaces):
    g.verify_seal()
    rows = []
    inp.approved = {g.key(r) for r in catalog if r["status"] == "ok"}
    g.need(inp.approved == surfaces.keys(), "invalid seal")
    for r in catalog:
        k = g.key(r)
        row = dict(**g.tag(k), status=r["status"], diameter_m="", k="", **dict.fromkeys(MODES, ""))
        rows.append(row)
        if k not in inp.approved:
            continue
        truth, d = inp.reference(k, pb)
        row.update(diameter_m=round(d, 6), k=round(float(r["g2"])-float(r["g1"]), 8))
        for name in MODES:
            z = average(surfaces[k], d, name)
            if z is not None:
                row[name] = round(z-truth, 6)
        if row["disc"] == "":
            row["status"] = "no_disc"
    g.need(inp.opened == inp.approved, "reference inventory")
    return rows


def weights(rows):
    nf = Counter((r["orbit"], r["record"]) for r in rows)
    no = Counter(o for o, f in nf)
    return np.array([1/(len(no)*no[r["orbit"]]*nf[r["orbit"], r["record"]]) for r in rows])


def metrics(rows, e):
    w = weights(rows)
    return dict(n=len(rows), frames=len({(r["orbit"], r["record"]) for r in rows}),
                bias=w @ e, mae=w @ abs(e), rmse=np.sqrt(w @ (e*e)))


def estimate(rows):
    w = weights(rows)
    e, k = (np.array([r[name] for r in rows]) for name in ("disc", "k"))
    return dict(t_px=(w @ (e*k))/(w @ (k*k)), constant_m=w @ e)


def transfer(rows, catalog):
    primary = [r for r in rows if r["disc"] != ""]
    tracks = sorted({r["orbit"] for r in primary})
    eligible = [o for o in tracks if len({r["record"] for r in primary if r["orbit"] == o}) >= 10]
    use = [r for r in primary if r["orbit"] in eligible]
    report = dict(eligible=eligible, folds={}, gate=False)
    if not use:
        return report
    gains = {g.key(r): (float(r["g1"]), float(r["g2"])) for r in catalog if r["status"] == "ok"}
    X = np.array([gains[g.key(r)] for r in use])
    W = np.sqrt(weights(use))[:, None]
    k = X[:, 1]-X[:, 0]
    report.update(estimate=estimate(use), gain_range=[k.min(), k.max()],
                  condition_columns=np.linalg.cond(W*X),
                  condition_k_intercept=np.linalg.cond(W*np.column_stack((k, np.ones(len(k))))),
                  condition_columns_intercept=np.linalg.cond(W*np.column_stack((X, np.ones(len(k))))))
    if len(eligible) < 2:
        return report
    all_rows = []
    errors = []
    wins = True
    for orbit in eligible:
        train = [r for r in use if r["orbit"] != orbit]
        left = [r for r in use if r["orbit"] == orbit]
        model = estimate(train)
        e, gain = (np.array([r[name] for r in left]) for name in ("disc", "k"))
        adjusted = np.column_stack((e, e-model["constant_m"], e-gain*model["t_px"]))
        all_rows += left
        errors.extend(adjusted)
        names = ("raw", "constant", "column")
        fold = {name: metrics(left, v) for name, v in zip(names, adjusted.T)}
        wins &= all(fold["column"][m] < fold["raw"][m] for m in ("mae", "rmse"))
        report["folds"][str(orbit)] = dict(trained=model, **fold)
    total = {name: metrics(all_rows, v) for name, v in zip(names, np.array(errors).T)}
    diff = total["constant"]["rmse"]-total["column"]["rmse"]
    report.update(total=total, gain_over_constant_m=diff,
                  gate=bool(len(eligible) >= 3 and wins and diff >= .10))
    return report


def summary(rows, catalog):
    results = {}
    for group in sorted({r["orbit"] for r in rows})+["all"]:
        z = [r for r in rows if group in ("all", r["orbit"])]
        stats = {}
        for name in MODES:
            pts = [r for r in z if r[name] != ""]
            if pts:
                stats[name] = metrics(pts, np.array([r[name] for r in pts]))
        good = [r for r in z if r["disc"] != ""]
        results[str(group)] = dict(n=len(z), status=dict(Counter(r["status"] for r in z)),
                                   estimate=estimate(good) if good else None, metrics=stats)
    return dict(groups=results, transfer=transfer(rows, catalog))


def clean(v):
    if isinstance(v, dict):
        return {a: clean(b) for a, b in v.items()}
    if isinstance(v, list):
        return [clean(b) for b in v]
    if isinstance(v, (np.floating, float)):
        return round(float(v), 8)
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    inputs, pb, catalog, surfaces = run(args.root.resolve())
    rows = evaluate(inputs, pb, catalog, surfaces)
    result = clean(summary(rows, catalog))
    g.emit("fit.csv", g.csv_text(rows), args.create)
    g.emit("summary.json", json.dumps(result, indent=2, allow_nan=False)+"\n", args.create)
    print("Fit inventory:", result["groups"]["all"]["status"])
    print("Transfer gate:", result["transfer"]["gate"])
