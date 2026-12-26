"""R001. Rebuild E000 independently, then probe the public E001 API on development data."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
import subprocess
import warnings
import tempfile
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import convolve1d

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "06_实验与结果/protocols"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def blur(a, sigma, mode):
    x = np.arange(-round(4*sigma), round(4*sigma)+1)
    w = np.exp(-0.5*(x/sigma)**2)
    w /= w.sum()
    return convolve1d(convolve1d(a, w, axis=1, mode=mode), w, axis=0, mode=mode)


def templates(cfg, seed, diameter, angle, k):
    """No lunargs imports. Fixed-point ray intersection, explicit bilinear sampling."""
    n, g = cfg["n"], cfg["gsd_m"]
    rng = np.random.default_rng(seed)
    tex = blur(rng.standard_normal((3*n, 3*n)), 0.8, "wrap")
    albedo = np.clip(0.5 + cfg["texture_sd"]*0.5*tex/tex.std(), 0.25, 0.67)
    cx, cy = g*rng.uniform(-0.65, 0.65, 2)
    radius, depth = diameter/2, diameter*cfg["depth_ratio"]
    sun, az = np.radians([cfg["sun_elevation_deg"], -27])

    def grid(factor):
        b = (np.arange(n*factor) + 0.5 - n*factor/2)*g/factor
        return b[None, :], b[:, None]

    def rho(x, y):
        return np.hypot(x-cx, y-cy)/radius

    def height(q):
        return depth*(0.09*np.exp(-0.5*((q-1)/0.14)**2)-np.maximum(0, 1-q*q)**2)

    q = rho(*grid(1))
    z = height(q)
    d = np.median(z[(q >= 0.86) & (q <= 1.1)]) - np.median(z[q <= 0.25])
    u, y = grid(k)

    def frame(a, pit):
        x0 = u/math.cos(a)
        x = x0
        if pit and a:
            for _ in range(30):
                nex = x0 + math.tan(a)*height(rho(x, y))
                if np.max(np.abs(x-nex)) < 5e-13:
                    x = nex
                    break
                x = nex
            else:
                raise ArithmeticError("fixed point failed")
        q = rho(x, y)
        gradient = depth/radius*(4*q*np.maximum(0, 1-q*q)
                   - 0.09*(q-1)/0.14**2*np.exp(-0.5*((q-1)/0.14)**2))
        along = ((x-cx)*math.cos(az) + (y-cy)*math.sin(az))/np.maximum(radius*q, 1e-15)
        shade = np.maximum(0, np.sin(sun)-np.cos(sun)*gradient*along)/np.hypot(1, gradient)
        s, t = x/g+(3*n-1)/2, y/g+(3*n-1)/2
        i, j = s.astype(int), t.astype(int)
        b = sum(albedo[j+l, i+m]*(1-abs(t-j-l))*(1-abs(s-i-m))
                for l, m in itertools.product(range(2), repeat=2))
        pixels = (b*shade).reshape(n, k, n, k).mean(axis=(1, 3))
        return blur(pixels, cfg["detector_sigma_px"], "reflect")

    a = math.radians(angle)
    # The fixed mimic at the design sun has exactly the pit's nadir radiance.
    return d, np.array([[frame(v, p) for v in (-a, a)] for p in (True, False)])


def probability(images, sigma):
    dist = np.sqrt(np.sum((images[0]-images[1])**2))/sigma
    return dist, 0.5*math.erfc(dist/math.sqrt(8))


def oracle(folder):
    cfg = load(PROTOCOL/"E000.json")
    manifest = load(folder/"manifest.json")
    for base, field in ((ROOT, "inputs"), (folder, "outputs")):
        for name, signature in manifest[field].items():
            require(sha(base/name) == signature, name)
    with (folder/"trials.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = [int(x.split("-")[1]) for x in cfg["roles"]["evaluation"]]
    keys = set(itertools.product(seeds, cfg["diameter_m"], cfg["half_angles_deg"]))
    require(len(keys) == len(rows) == manifest["rows"], "plan count")
    errors, relative, stats = [], [], {}
    for row in rows:
        seed, d, a = int(row["seed"]), int(row["diameter_m"]), float(row["half_angle_deg"])
        keys.remove((seed, d, a))
        depth, frames = templates(cfg, seed, d, a, cfg["subpixels"])
        dist, p = probability(frames, cfg["noise_sd"])
        stats.setdefault((d, a), []).append((p, depth*p))
        relative.append(abs(float(row["optimal_error"])/p-1))
        errors.append([abs(float(row[k])-val) for k, val in zip(
            ("measured_depth_m", "separation", "optimal_error", "mae_floor_m", "max_radiance_gap"),
            (depth, dist, p, depth*p, np.max(abs(frames[0]-frames[1]))))])
        if (seed, d, a) == (17, 4, 4):
            # Independent full-image classification under both labels. No projected statistic.
            rng = np.random.default_rng(9001)
            wrong = 0
            for b in range(80):
                obs = frames[b % 2] + rng.normal(0, cfg["noise_sd"], (50, *frames.shape[1:]))
                loss = [np.sum((obs-c)**2, axis=(1, 2, 3)) for c in frames]
                wrong += int(np.sum(np.argmin(loss, axis=0) != b % 2))
            mc = dict(seed=seed, diameter_m=d, half_angle_deg=a, theory=p, wrong=wrong, n=4000)
    summary = load(folder/"summary.json")
    expected = {key: np.median(values, axis=0) for key, values in stats.items()}
    for item in summary["curve"]:
        key = item["diameter_m"], item["half_angle_deg"]
        require(item["n"] == len(seeds), "cluster count")
        np.testing.assert_allclose(expected.pop(key), [item["median_error"], item["median_lower_bound_m"]],
                                   atol=1e-9, rtol=0)
    require(not keys and not expected and np.max(errors) < 1e-8 and max(relative) < 1e-7, "E000 rebuild")
    k9 = [probability(templates(cfg, seed, 4, 16, 9)[1], cfg["noise_sd"])[1] for seed in seeds]
    return dict(rows=len(rows), revision=manifest["revision"], manifest_sha256=sha(folder/"manifest.json"),
                full_4deg_median=[np.median(np.array(stats[d, 2])[:, 0]) for d in cfg["diameter_m"]],
                max_relative_probability=max(relative),
                max_abs=dict(zip(["depth_m", "separation", "probability", "risk_m", "radiance_gap"],
                                 np.max(errors, axis=0))), full_raster_mc=mc,
                d4_a16_median_error_k3_k9=[np.median(np.array(stats[4, 16])[:, 0]), np.median(k9)],
                zeros_mc_positive_theory=sum(float(r["monte_carlo_error"]) == 0 < float(r["optimal_error"])
                                             for r in rows),
                max_nadir_gap_csv=max(float(r["max_radiance_gap"]) for r in rows
                                      if not float(r["half_angle_deg"])))


REV = "72d11e4beff003872156d2a5a257a95760595cef"


def snapshot():
    """Read the committed scorer from Git. No checkout or writes to the author's tree."""
    tmp = ROOT/"local/R001"
    tmp.mkdir(parents=True, exist_ok=True)
    require(Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT)
                 .decode("utf-8").strip()).resolve() == ROOT, "unexpected git root")
    with tempfile.TemporaryDirectory(dir=tmp) as folder:
        dest = Path(folder)/"lunargs"
        dest.mkdir()
        for name in "__init__ evaluate metrics records scene series splat sweep".split():
            blob = f"{REV}:05_算法代码/src/lunargs/{name}.py"
            data = subprocess.check_output(["git", "show", blob], cwd=ROOT)
            (dest/(name+".py")).write_bytes(data)
        sys.path.insert(0, folder)
        return dict(revision=REV, **probes())


def score_tests(cfg, case, patch, images, fit, angles):
    from lunargs import evaluate, sweep, records
    stereo = sweep.estimate(images, angles, cfg["gsd_m"], cfg["stereo"])
    pred = {m: np.where(fit["opacity"] >= cfg["opacity_threshold"], fit[m+"_m"], np.nan)
            for m in ("mean", "median", "mode")}
    pred.update(sweep=stereo, zero=np.zeros_like(stereo))
    saved = dict(images=images, **fit)

    def assess(predictions):
        return list(evaluate.assess(cfg, case, saved, predictions, patch.ground(), patch))

    def simple(rows):
        return dict(n_common=rows[0]["n_common"], n_floor=rows[0]["n_floor"],
                    truth_m=rows[0]["truth_m"], measured=rows[0]["measured"],
                    delta_m=(rows[1]["depth_ae_m"]-rows[0]["depth_ae_m"] if rows[0]["measured"] else None))

    full = assess(pred)
    ab = assess({k: pred[k] for k in ("mean", "median")})
    floor = patch.regions()[1]
    hole = assess(dict(pred, sweep=np.where(floor, np.nan, stereo)))
    one_hole = stereo.copy()
    one_hole.flat[np.flatnonzero(floor & np.isfinite(pred["mean"]))[0]] = np.nan
    gap = assess(dict(pred, sweep=one_hole))
    with warnings.catch_warnings(record=True):
        flat = sweep.estimate(np.zeros_like(images), angles, cfg["gsd_m"], cfg["stereo"])
        empty = assess(dict(pred, sweep=flat))
        try:
            records.encode(evaluate.summarize(cfg, empty))
            serializable = True
        except ValueError:
            serializable = False
    one = evaluate.summarize(cfg, full)
    fake = [dict(full[0], method="mean", depth_ae_m=0.1),
            dict(full[1], method="median", depth_ae_m=0.2)]
    duplicate = evaluate.compare(fake+[dict(fake[-1], depth_ae_m=0.7)], case[-1])
    return dict(AB=simple(ab), five=simple(full), one_sweep_cell_missing=simple(gap),
                only_sweep_floor_removed=simple(hole),
                flat_sweep_valid=int(np.isfinite(flat).sum()), empty_summary_serializable=serializable,
                single_case_summary_n_fits=one["n_fits"], single_case_summary_n_rows=one["n_rows"],
                duplicate_delta_m=duplicate["delta_m"])


def probes():
    """Exercise actual interfaces only on a development seed and throwaway synthetic examples."""
    import torch
    from lunargs import series, records, splat, metrics

    cfg = load(PROTOCOL/"E001.json")
    case = (3, "wide", 8, "P", 11)
    changed = dict(cfg, views=dict(sorted(cfg["views"].items())))
    pa, a, x = series.make_input(cfg, case)
    _, b, y = series.make_input(changed, case)
    sig1, sig2 = (series.fit_signature(p, "cpu") for p in (cfg, changed))
    require(a == b and case in set(series.cases(cfg, "development")), "development only")
    fit = splat.fit_scene(x, a, cfg["gsd_m"], seed=case[-1], device="cpu", steps=cfg["steps"],
                          chunk_rows=cfg["chunk_rows"], smooth_weight=cfg["smooth_weight"])
    tmp = ROOT/"local/R001"
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        path = Path(scratch)
        name = series.tag(case)
        np.savez(path/(name+".npz"), signature=sig1, case=name, images=x, **fit)
        try:
            result = series.read_fit(path, case, sig2)
            stale = not np.array_equal(result["images"], y)
        except ValueError:
            stale = False
    # Different text identifiers, same numerical seed after parsing.
    aliases = {"development": ["texture-3"], "evaluation": ["texture-03"]}
    try:
        records.check_roles(aliases)
        accepted = True
    except ValueError:
        accepted = False
    m = cfg["margin_px"]
    roi = np.s_[m:-m, m:-m]
    w = fit["opacity"][roi]
    valid = w >= cfg["opacity_threshold"]
    rr, cc = np.mgrid[-2:3, -2:3]
    r2 = rr**2+cc**2
    alpha = 0.995*np.exp(-0.5*r2[r2 > 0]/splat._DEFAULTS.sigma_xy_px**2)
    upper = 1-np.prod(1-alpha)
    # A synthetic wrong-mask counterexample, separate from evaluate.assess.
    _, floor = pa.regions()
    truth = pa.ground()
    mask = np.isin(np.arange(truth.size).reshape(truth.shape), np.flatnonzero(floor)[:floor.sum()//4])
    pred = np.where(mask, np.nan, truth)
    small = series.Patch.make(cfg, case[0], 4)
    _, sfloor = small.regions()
    T = np.zeros_like(sfloor)
    T[roi] = True
    test = metrics.compare_crater_depths(small.ground(), {"A": small.ground(), "B": small.ground()},
              target=T, center_rc=tuple((cfg["n"]-1)/2 + t/cfg["gsd_m"] for t in small.center[::-1]),
              radius_m=2, dx_m=cfg["gsd_m"], dy_m=cfg["gsd_m"], floor_fraction=cfg["floor_radius_ratio"],
              rim_band=tuple(cfg["rim_band"]))
    # Estimate geometric support from metadata alone. No evaluation images or scores.
    counts = []
    for ident in cfg["roles"]["evaluation"]:
        rng = np.random.default_rng(int(ident.split("-")[1]))
        rng.normal(size=(3*cfg["n"],)*2)
        center = rng.uniform(-0.65, 0.65, 2)
        u, v = np.indices((cfg["n"],)*2) - (cfg["n"]-1)/2
        counts.append(int(np.sum(np.hypot(u-center[0], v-center[1])*cfg["gsd_m"] <= 0.5)))
    plan = list(series.cases(cfg))
    return dict(torch=torch.__version__, development_case=series.tag(case), planned=len(plan),
                evaluation_probes=score_tests(cfg, case, pa, x, fit, a),
                primary=sum((c[1], c[3], c[-1]) == ("wide", "P", 11) for c in plan),
                order=[list(p["views"]) for p in (cfg, changed)], same_signature=sig1 == sig2,
                cache_accepts_stale_input=stale, changed_pixels=int(np.sum(x != y)),
                input_hashes=[hashlib.sha256(i.tobytes()).hexdigest() for i in (x, y)],
                image_diff_rms=float(np.sqrt(np.mean((x-y)**2))),
                alias_passes=accepted, alias_seeds=[series.seed_id(k[0]) for k in aliases.values()],
                max_neighbor_mass=upper, max_one_neighbor=alpha.max(), min_center_mass_at_cutoff=0.5-upper,
                valid=int(valid.sum()), opacity_min=float(w.min()), above_twice_bound=int((w > 2*upper).sum()),
                median_ne_peak=int(((fit["mode_m"][roi] != fit["median_m"][roi]) & valid).sum()),
                dev_d4_floor=int(sfloor.sum()), dev_d4_patch_depth_m=small.measure(small.ground()),
                dev_d4_metrics_status=test.status, design_d4_floor_counts=counts,
                d8_floor=int(floor.sum()), d8_drop=int(mask.sum()),
                d8_perfect_on_support_abs_error_wrong_mask_m=abs(pa.measure(pred)-pa.measure(truth)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--e000", type=Path, help="read-only records/E000 folder")
    parser.add_argument("--e001", action="store_true", help="CPU development test")
    args = parser.parse_args()
    if not (args.e000 or args.e001):
        parser.error("select --e000 PATH and/or --e001")
    data = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    if args.e000:
        data["E000"] = oracle(args.e000)
    if args.e001:
        data["E001"] = snapshot()
    print(json.dumps(data, indent=2, allow_nan=False))
