"""Read-only imports, in-memory CPU refits and a post-fit support audit. No E001 writes."""
import one_cpu  # set process-local limits before numerical imports

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from bounds import (depth, extent, footprint, gap, interval, mode_cost, quantile, rays,
                    readouts, shared_quantile, tv_ranges)

HERE = Path(__file__).resolve().parent
CONFIG = dict(n=64, gsd_m=.5, depth_ratio=.13, subpixels=3, detector_sigma_px=.65,
              sun_elevation_deg=42., texture_sd=.12, noise_sd=.015,
              views=dict(small=[-2., 2.], large=[-16., 16.]))
TAU, DELTA, EPS = .01, .05, .10
SEEDS = (1031, 1049, 1193, 1201, 1297, 1361, 1429, 1597)
CONTROLS = (1031, 1597)
STEPS, INIT = 100, 11


def source_files(root):
    src = root/"05_算法代码"/"src"/"lunargs"
    files = [src/(n+".py") for n in ("splat", "series", "metrics", "evaluate")]
    files.append(root/"local"/"04_训练输出"/"E001"/"trials.csv")
    return files


def hashes(files):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def summarized_trials(path):
    """Exclusively descriptive. trials.csv does not encode per-pixel supports or common masks."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    records = []
    for method in ("mean", "median", "mode"):
        selected = [r for r in raw if (r["kind"], r["init"], r["views"], r["method"])
                    == ("P", "11", "wide", method)]
        if len(selected) != 24 or len({(r["texture"], r["diameter_m"]) for r in selected}) != 24:
            raise ValueError("unexpected wide P cases")
        for dm in (4, 8, 16, None):
            group = [r for r in selected if dm is None or float(r["diameter_m"]) == dm]
            ok = [r for r in group if int(r["measured"])]
            values = np.array([[float(r[k]) for k in ("truth_m", "depth_m")] for r in ok])
            if not np.isfinite(values).all():
                raise ValueError("nonfinite measured row")
            y, x = values.T
            records.append(dict(method=method, diameter_m=dm or "all", n=len(group),
                                measured=len(ok), strict=sum(r["strict_status"] == "ok" for r in ok),
                                mean_truth_m=y.mean(), mean_readout_m=x.mean(),
                                mae_m=np.mean(abs(x-y)), under_by_more_than_010=int(np.sum(y-x > EPS)),
                                max_fraction_readout=float(np.max(x/y))))
    return records


def snapshot(splat, images, angles):
    """Observe final extraction calls without patching code or editing parameters."""
    params, strips = [], []
    render, stats = splat._render.__code__, splat._statistics.__code__

    def capture(frame, event, arg):
        if event != "call":
            return
        if frame.f_code is render and not params and frame.f_locals["extract_gsd"] is not None:
            params.extend(x.detach().cpu().numpy().copy() for x in frame.f_locals["params"])
        if frame.f_code is stats:
            strips.append(tuple(frame.f_locals[k].detach().cpu().numpy().copy()
                                for k in ("heights", "weights")))

    old = sys.getprofile()
    sys.setprofile(capture)
    try:
        fit = splat.fit_scene(images, angles, CONFIG["gsd_m"], seed=INIT, steps=STEPS, device="cpu")
    finally:
        sys.setprofile(old)
    if len(params) != 3 or not strips:
        raise RuntimeError("missing final field")
    # Different strips can have different padded lengths. Keep all positive terms.
    n = CONFIG["n"]
    max_len = max(h.shape[-1] for h, _ in strips)
    merged = []
    for axis in range(2):
        parts = []
        for strip in strips:
            v = strip[axis].reshape(strip[axis].shape[0], -1, strip[axis].shape[-1])[:, :n]
            parts.append(np.pad(v, ((0, 0), (0, 0), (0, max_len-v.shape[2]))))
        merged.append(np.concatenate(parts))
    return fit, params, merged


def analyze(patch, kind, fit, params, recorded, metrics, wide):
    z = params[0].astype(float)*CONFIG["gsd_m"]
    h1, w1 = footprint(z, params[2])
    h2, w2 = recorded
    shape = z.shape
    if h2.shape[:2] != shape:
        raise ValueError("incomplete hooks")

    def compact(h, w):
        zh, p = rays(h.reshape(z.size, -1), w.reshape(z.size, -1))
        if np.any(p[:, 25:] > 0):
            raise ValueError("unexpected footprint")
        return np.where(p[:, :25] > 0, zh[:, :25], 0), p[:, :25]

    a, b = compact(h1, w1)
    h, p = compact(h2, w2)
    np.testing.assert_array_equal(h, a)
    diff = dict(weight=float(np.max(abs(p-b))),
                opacity=float(np.max(abs(w1.sum(-1)-fit["opacity"]))))
    pred = {k: v.reshape(shape) for k, v in readouts(h, p).items()}
    for key, image in pred.items():
        diff[key+"_m"] = float(np.max(abs(image-fit[key+"_m"])))
    if not np.isfinite(list(diff.values())).all() or max(diff.values()) > 2e-6:
        raise ArithmeticError(diff)
    region = np.zeros(shape, bool)
    region[8:-8, 8:-8] = True
    valid = region & (fit["opacity"] >= .10) & (p.max(1).reshape(shape) >= TAU)
    valid &= np.logical_and.reduce([np.isfinite(image) for image in pred.values()])
    ring, floor = patch.regions()
    if np.any((ring | floor) & ~region) or np.any(ring & floor):
        raise ValueError("incompatible zones")
    take = (ring | floor) & valid
    if take.sum() != (ring | floor).sum():
        raise ValueError("new case needs an explicit missing-pixel analysis")
    rim = ring[take]
    h, p = h[take.ravel()], p[take.ravel()]
    unit = CONFIG["gsd_m"]
    target = patch.ground(kind)
    check = metrics.compare_crater_depths(
        target, {k: np.where(valid, v, np.nan) for k, v in pred.items()},
        target=region, center_rc=((shape[0]-1)/2+patch.center[1]/unit,
                                  (shape[1]-1)/2+patch.center[0]/unit),
        radius_m=patch.radius, dx_m=unit, dy_m=unit, floor_fraction=.25, rim_band=(.86, 1.10))
    truth = depth(target[take], rim)
    calculated = {key+"_m": depth(v[take], rim) for key, v in pred.items()}
    if check.status == "ok":
        np.testing.assert_allclose(check.reference_depth_m, truth)
        for k, value in check.depths_m.items():
            np.testing.assert_allclose(calculated[k+"_m"], value)
    counts = tuple(int(np.ceil(.75*r.sum())) for r in (ring, floor))
    lo, hi = extent(h, p)
    relaxed = interval(lo, hi, rim)
    thresh = interval(*extent(h, p, TAU), rim)
    qmin, qmax = shared_quantile(h, p, rim)
    qlimits = qmin[0], qmax[0]
    for dq, q in (qmin, qmax):
        np.testing.assert_allclose(depth(quantile(h, p, q), rim), dq, rtol=0, atol=1e-12)
    all_masks = interval(lo, hi, rim, counts)
    truth_masks = interval(target[take], target[take], rim, counts)
    mask_gap = max(0., truth_masks[0]-all_masks[1], all_masks[0]-truth_masks[1])
    nominal = readouts(h, p)
    tv = tv_ranges(h, p, DELTA)
    tv_bounds = {}
    for k, (lower, upper) in tv.items():
        r = interval(lower, upper, rim)
        fixed = calculated[("median" if k == "quantile" else k)+"_m"]
        if not relaxed[0]-1e-8 <= r[0] <= fixed+1e-8 or not fixed-1e-8 <= r[1] <= relaxed[1]+1e-8:
            raise ArithmeticError("TV nesting")
        tv_bounds.update({k+"_tv_lo_m": r[0], k+"_tv_hi_m": r[1]})
    if not (relaxed[0] <= qlimits[0] <= calculated["median_m"] <= qlimits[1] <= relaxed[1]):
        raise ArithmeticError("shared quantile nesting")
    for key, value in nominal.items():
        np.testing.assert_allclose(depth(value, rim), calculated[key+"_m"])
    costs, _ = mode_cost(p)
    # Only a compatibility check against published scalars; no E001 cache or mask.
    reported = dict(wide_measured="", wide_truth_m="", wide_mean_m="", wide_rmse_delta="",
                    counts_hi_m="", counts_gap_m="")
    if wide is not None:
        reported.update(wide_measured=int(wide["measured"]),
                        wide_rmse_delta=abs(fit["image_rmse"]-float(wide["image_rmse"])))
        if int(wide["measured"]):
            exact_counts = int(wide["n_rim"]), int(wide["n_floor"])
            best = interval(lo, hi, rim, exact_counts)
            ref = float(wide["truth_m"])
            reported.update(wide_truth_m=ref, wide_mean_m=float(wide["depth_m"]),
                            counts_hi_m=best[1], counts_gap_m=gap(ref, best))
    return dict(strict=check.status, common=int(valid.sum()), rim=int(rim.sum()),
                floor=int((~rim).sum()), truth_m=truth, **calculated,
                q_lo_m=qmin[0], q_hi_m=qmax[0], q_at_hi=qmax[1],
                subset_lo_m=relaxed[0], subset_hi_m=relaxed[1], gap_m=gap(truth, relaxed),
                strong_lo_m=thresh[0], strong_hi_m=thresh[1],
                dropped_max=float(np.max(np.where(p < TAU, p, 0.).sum(1))),
                global_span_m=float(np.ptp(z)), any75_hi_m=all_masks[1],
                any75_truth_lo_m=truth_masks[0], any75_gap_m=mask_gap,
                min_peak=float(p.max(1).min()), **tv_bounds, **reported), diff, float(np.min(abs(costs[p > 0]-DELTA)))


def table(rows):
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: format(v, ".17g" if k == "q_at_hi" else ".10g") if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()})
    return buf.getvalue()


def run(root):
    paths = source_files(root)
    before = hashes(paths)
    reference = summarized_trials(paths[-1])
    with paths[-1].open(encoding="utf-8-sig", newline="") as f:
        wide = {(int(r["texture"]), int(r["diameter_m"])): r for r in csv.DictReader(f)
                if (r["kind"], r["init"], r["views"], r["method"]) == ("P", "11", "wide", "mean")}
    torch = one_cpu.load_torch()
    sys.path.insert(0, str(paths[0].parents[1]))
    from lunargs import series, splat, metrics
    if [Path(m.__file__).resolve() for m in (splat, series, metrics)] != paths[:3]:
        raise RuntimeError("unexpected source root")
    rows, checks, slacks = [], [], []
    for seed in SEEDS:
        for view in CONFIG["views"]:
            if view == "small" and seed not in CONTROLS:
                continue
            extra = [(16, "M")] if view == "large" and seed in CONTROLS else []
            for dm, kind in [(4, "P"), (8, "P"), (16, "P")] + extra:
                case = (seed, view, dm, kind, INIT)
                patch, angles, images = series.make_input(CONFIG, case)
                fit, params, recorded = snapshot(splat, images, angles)
                fit["image_rmse"] = float(np.sqrt(np.mean((fit["fitted"].astype(float)-images)**2)))
                match = wide[seed, dm] if view == "large" and kind == "P" else None
                values, diff, slack = analyze(patch, kind, fit, params, recorded, metrics, match)
                rows.append(dict(seed=seed, view=view, diameter_m=dm, kind=kind, **values))
                checks.append(diff)
                slacks.append(slack)
                print(case, "truth / upper", round(values["truth_m"], 4),
                      round(values["subset_hi_m"], 4), flush=True)
    if len(rows) != 32 or sum(r["wide_measured"] == 1 for r in rows) != 16:
        raise RuntimeError("unexpected experiment size")
    if before != hashes(paths) or torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("source or thread count changed")
    info = dict(input_sha256=before, controlled_config=CONFIG, steps=STEPS, init=INIT,
                tau=TAU, tv=DELTA, tolerance_m=EPS, threads=1, device="cpu",
                torch=torch.__version__, numpy=np.__version__, seed_count=len(SEEDS),
                checks_max={k: max(c[k] for c in checks) for k in checks[0]},
                min_mode_cost_distance_to_budget=min(slacks))
    return {"controlled.csv": table(rows), "e001_summary.csv": table(reference),
            "checks.json": json.dumps(info, indent=2, sort_keys=True)+"\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    for name, text in run(args.repo.resolve()).items():
        path = HERE/name
        if args.write:
            path.write_text(text, encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != text:
            raise SystemExit("mismatch: "+name)
        print("wrote" if args.write else "verified", name)
    print(f"{perf_counter()-start:.2f} s")
