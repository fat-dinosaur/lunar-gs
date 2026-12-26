"""Independent ledger, sampling, and classical-estimator checks on the committed E001 records."""
import csv
import hashlib
import io
import itertools
import json
import subprocess

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from simulation import ROOT, require, templates

REV = "919d9124157f8b5652ccb99f1154da3bf2303458"
EX = "06_实验与结果"
METHODS = ("mean", "median", "mode", "sweep", "zero")


def blob(name, rev=REV):
    return subprocess.check_output(["git", "show", f"{rev}:{name}"], cwd=ROOT)


def ledger():
    folder = f"{EX}/records/E001/"
    manifest = json.loads(blob(folder+"manifest.json"))
    for k, v in manifest["outputs"].items():
        require(hashlib.sha256(blob(folder+k)).hexdigest() == v, k)
    for k, v in manifest["inputs"].items():
        require(hashlib.sha256(blob(k, manifest["revision"])).hexdigest() == v, k)
        require(blob(k) == blob(k, manifest["revision"]), k)
    cfg = json.loads(blob(f"{EX}/protocols/E001.json"))
    seeds = [int(t.split("-")[1]) for t in cfg["roles"]["evaluation"]]
    plan = set()
    for t, view, d, k in itertools.product(seeds, cfg["views"], cfg["diameter_m"], cfg["kinds"]):
        repeat = view in cfg["repeats_for"] and d == cfg["repeat_diameter_m"]
        for f in (cfg["fits"] if repeat else cfg["fits"][:1]):
            plan.add((t, view, d, k, f))
    data = {}
    for r in csv.DictReader(io.StringIO(blob(folder+"trials.csv").decode("utf8"))):
        key = int(r["texture"]), r["views"], int(r["diameter_m"]), r["kind"], int(r["init"])
        method = r["method"]
        require(method not in data.setdefault(key, {}), "duplicate")
        data[key][method] = r
        if int(r["measured"]):
            ae = abs(float(r["depth_m"])-float(r["truth_m"]))
            require(abs(ae-float(r["depth_ae_m"])) < 2e-10, "loss")
        else:
            require(all(not r[k] for k in ("depth_m", "truth_m", "depth_ae_m")), "missing")
    require(set(data) == plan and len(plan)*len(METHODS) == manifest["rows"], "plan")
    for fit in data.values():
        require(set(fit) == set(METHODS), "method keys")
        for field in ("measured", "strict_status", "n_common", "truth_m", "n_floor", "n_rim"):
            require(len({row[field] for row in fit.values()}) == 1, field)
    return cfg, data, json.loads(blob(folder+"summary.json"))


def zones(cfg, seed, d):
    n, g = cfg["n"], cfg["gsd_m"]
    rng = np.random.default_rng(seed)
    rng.normal(size=(3*n, 3*n))
    cx, cy = rng.uniform(-.65, .65, 2)
    y, x = np.indices((n, n)) - (n-1)/2
    q = np.hypot(x-cx, y-cy)*g/(d/2)
    a, b = cfg["rim_band"]
    return q <= cfg["floor_radius_ratio"], (q >= a) & (q <= b)


def independent_sweep(cfg, seed, d, floor, rim):
    """Rebuild the P/wide paired images and solve a two-view SSD sweep on its entire own support."""
    angle = cfg["views"]["wide"][-1]
    truth, images = templates(cfg, seed, d, angle, cfg["subpixels"])
    stream = np.random.default_rng([seed, d, list(cfg["views"]).index("wide"), 123])
    data = np.clip(images[0]+stream.normal(0, cfg["noise_sd"], images[0].shape), 0, 1).astype("f4")
    n, g, margin = cfg["n"], cfg["gsd_m"], cfg["margin_px"]
    y, x = np.indices((n, n))
    u = (x-(n-1)/2)*np.cos(np.radians(angle))+(n-1)/2
    params = cfg["stereo"]
    inc = params["increment_m"]
    end = round(params["max_abs_m"]/inc)
    heights = np.arange(-end, end+1)*inc
    losses = []
    # For two views, pointwise population variance is SSD/4.
    for z in heights:
        du = z*np.sin(np.radians(angle))/g
        a, b = [map_coordinates(frame.astype(float), [y, u+shift], order=3, mode="mirror")
                for frame, shift in zip(data, (du, -du))]
        losses.append(uniform_filter((a-b)**2/4, params["window"]))
    best, nxt = np.partition(losses, kth=1, axis=0)[:2]
    pred = heights[np.argmin(losses, axis=0)]
    pred[nxt-best <= 1e-15] = np.nan
    require(np.isfinite(pred[margin:-margin, margin:-margin]).all(), "own sweep support")
    depth = np.median(pred[rim])-np.median(pred[floor])
    return float(truth), float(depth)


def audit():
    cfg, data, summary = ledger()
    roi = (cfg["n"]-2*cfg["margin_px"])**2
    primary, measured, strict, full_loss, failures = {}, {}, {}, [], []
    removed = []
    mode_identical, full_sweep, missing = 0, 0, 0
    flat = {k: {m: [] for m in METHODS} for k in ["M", "F"]}
    for (t, v, d, k, f), fit in sorted(data.items()):
        a, b, p, s, z = (fit[method] for method in METHODS)
        mode_identical += int(p["depth_m"] == b["depth_m"] and bool(b["depth_m"]))
        missing += int(not int(b["measured"]))
        full_sweep += int(float(s["coverage"]) == 1 and float(z["coverage"]) == 1)
        require(all(round(float(fit[name]["coverage"])*roi) == int(a["n_common"])
                    for name in METHODS[:3]), "unexpected non-Gaussian support loss")
        floor, rim = zones(cfg, t, d)
        valid = min(int(b["n_floor"])/floor.sum(), int(b["n_rim"])/rim.sum()) >= cfg["require_region_fraction"]
        require(valid == bool(int(b["measured"])), "coverage rule")
        if k in flat and (v, f) == ("wide", 11) and valid:
            for m in METHODS:
                flat[k][m].append(abs(float(fit[m]["depth_m"])))
        if (k, v, f) != ("P", "wide", 11):
            continue
        key = t, d
        primary[key] = fit
        gt, est = independent_sweep(cfg, t, d, floor, rim)
        full_loss.append(abs(est-gt))
        if not valid:
            failures.append([t, d, int(b["n_floor"]), int(floor.sum()), int(b["n_rim"]), int(rim.sum())])
            continue
        if int(b["n_floor"]) == floor.sum() and int(b["n_rim"]) == rim.sum():
            require(abs(float(s["depth_m"])-est) < 1e-7, "complete sweep mismatch")
        measured[key] = float(b["depth_ae_m"])-float(a["depth_ae_m"])
        if b["strict_status"] == "ok":
            strict[key] = measured[key]
        removed.append([abs(float(s["depth_m"])-est), abs(float(b["truth_m"])-gt)])
    require(len(primary) == 24, "primary plan")

    def describe(values, field):
        groups = {}
        for (t, d), v in values.items():
            groups.setdefault(t, []).append(v)
        means = np.array([np.mean(g) for g in groups.values()])
        draws = np.random.default_rng(606).choice(means, (10000, len(means))).mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        q = summary[field]
        np.testing.assert_allclose([means.mean(), lo, hi], [q["delta_m"], q["low_m"], q["high_m"]],
                                   atol=2e-10, rtol=0)
        loo = [(means.sum()-x)/(len(means)-1) for x in means]
        return dict(pairs=len(values), by_texture={str(t): dict(n=len(g), delta_m=np.mean(g))
                         for t, g in groups.items()}, delta_m=means.mean(), bootstrap_m=[lo, hi],
                    leave_one_range_m=[min(loo), max(loo)])

    complete = [t for t in sorted({t for t, d in primary}) if all((t, d) in measured for d in cfg["diameter_m"])]
    sizes = {str(d): [v for (_, size), v in measured.items() if size == d] for d in cfg["diameter_m"]}
    n_per_texture = {t: sum(s == t for s, _ in measured) for t, _ in measured}
    weights = {str(d): sum(1/n_per_texture[t] for t, size in measured if size == d)/len(n_per_texture)
               for d in cfg["diameter_m"]}
    return dict(revision=REV, fits=len(data), rows=len(data)*len(METHODS), unmeasured_fits=missing,
                primary_effective_weights=weights,
                flat_mean_abs_depth_m={k: {m: np.mean(v) for m, v in methods.items()}
                                       for k, methods in flat.items()},
                flat_n={k: len(methods["mean"]) for k, methods in flat.items()},
                mode_equal_median_measured=mode_identical, full_sweep_and_zero=full_sweep,
                failures_texture_d_floor_valid_total_rim_valid_total=failures,
                primary=describe(measured, "primary"), strict=describe(strict, "primary_strict"),
                by_diameter={k: dict(pairs=len(g), delta_m=np.mean(g)) for k, g in sizes.items()},
                complete_textures=complete, complete_delta_m=np.mean([v for (t, d), v in measured.items()
                                                                   if t in complete]),
                primary_min_global_coverage=min(float(fit["mean"]["coverage"]) for fit in primary.values()),
                paired_row_mean_loss_m={m: np.mean([float(primary[key][m]["depth_ae_m"]) for key in measured])
                                       for m in METHODS},
                sweep_own_24_mae_depth_m=np.mean(full_loss),
                max_depth_difference_sweep_own_vs_common_m=np.max(removed, axis=0)[0],
                max_depth_difference_truth_own_vs_common_m=np.max(removed, axis=0)[1])


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
