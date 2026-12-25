"""Rebuild only analytic patches and the designated two development terrains."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[4] if HERE.parents[2].name == "worktrees" else HERE.parents[1]
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from lunargs import curvature_oblique as ob
from analytic import simulate

TERRAIN = MAIN / "05_算法代码" / "src" / "lunargs" / "terrain.py"
spec = importlib.util.spec_from_file_location("terrain_development", TERRAIN)
terrain = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = terrain
spec.loader.exec_module(terrain)

CASES = [
    # name, angles, pitch, half-range, backend
    ("frozen", (-16, 16), .5, 3., "compat"),
    ("symmetric", (-16, 16), .5, 3., "native"),
    ("expanded", (-16, 16), .5, 6., "native"),
    ("cross", (-6, 26), .5, 6., "native"),
    ("same", (6, 26), .5, 6., "native"),
    ("weak", (19, 23), .5, 6., "native"),
    ("wide", (-28, 30), .5, 6., "native"),
    ("large", (-6, 26), .6, 12., "native"),
]
ANALYTIC = [
    ("nadir", (0, 26)), ("same", (12, 32)), ("weak", (19, 23)),
    ("tilt", (30, 54)), ("high", (48, 58)), ("edge", (50, 62)),
    ("steep", (50, 70)), ("wide", (-50, 26)),
    ("no_gain", (12, 32)), ("wrong_psf", (12, 32)),
]
STEPS = 100


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def fingerprint():
    paths = [Path(__file__), TERRAIN, HERE / "analytic.py", HERE / "plan.md",
             HERE.parent / "tests" / "test_pyramid_oblique.py",
             *(SRC / "lunargs" / (name+".py") for name in
               ("curvature_oblique", "curvature", "pyramid", "pyramid_batch"))]
    return {p.name: digest(p) for p in paths}


def check_lock():
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf8"))
    if fingerprint() != lock["files"] or any(digest(HERE / p) != s for p, s in lock["dev"].items()):
        raise RuntimeError("locked implementation or development evidence changed")


def write_json(path, contents):
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(contents, indent=2, allow_nan=False), file=f)


def seal():
    if json.loads((HERE / "run3.json").read_text(encoding="utf8"))["files"] != fingerprint():
        raise RuntimeError("development must match the current files")
    evidence = {p: digest(HERE / p) for p in ["run3.json", "worlds3.csv", "analytic.csv"]}
    write_json(HERE / "lock.json", dict(files=fingerprint(), dev=evidence))


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def solve(images, angles, pitch, **options):
    start = time.perf_counter()
    out = ob.fit_scene(images, angles, pitch, steps=STEPS, seed=11, device="cpu", **options)
    return out, time.perf_counter()-start


def mae(prediction, truth, use):
    if not use.any():
        return None
    values = prediction[use] - truth[use]
    if not np.all(np.isfinite(values)):
        raise RuntimeError("nonfinite on common measurement support")
    return float(np.mean(np.abs(values)))


def analytic_cases():
    rows, timings = [], {}
    for label, angles in ANALYTIC:
        images, truth = simulate(angles, .8, 4.8)
        sigmas = .65 if label == "wrong_psf" else (.55, .85)
        kw = dict(max_abs_m=8., detector_sigma_px=sigmas, offsets_px=(.35, -.45),
                  noise_sd=.003, balance=(label != "no_gain"), mode="native")
        out, timings[label] = solve(images, angles, .8, **kw)
        mask = out["valid"]
        if label == "same":
            repeat, _ = solve(images, angles, .8, **kw)
            for key in out:
                np.testing.assert_array_equal(out[key], repeat[key])
        rows.append(dict(case=label, a=angles[0], b=angles[1], n=int(mask.sum()),
                         coverage=mask.mean(), conservative=out["valid_all_depth"].mean(),
                         gain_ratio=out["gains"][0]/out["gains"][1],
                         init_mae_m=mae(out["init_mean_m"], truth, mask),
                         mae_m=mae(out["mean_m"], truth, mask),
                         misregistered_mae_m=mae(out["chart_centers_m"], truth, mask),
                         bias_m=float(np.mean((out["mean_m"]-truth)[mask])),
                         image_sha=sha(images), output_sha=sha(out["height_m"])))
    return rows, timings


def worlds(seed):
    if seed == 9:
        check_lock()
    elif seed != 3:
        raise ValueError("development seeds only")
    rows, timings, completed = [], {}, []
    for label, angles, pitch, size, mode in CASES:
        t = terrain.Terrain.make(seed, 8, gsd_m=pitch)
        t0 = 0.
        for kind in "PMF":
            images = t.observe(kind, angles, noise_seed=(seed << 8)+8)[1].astype("<f4")
            out, elapsed = solve(images, angles, pitch, max_abs_m=size, mode=mode)
            t0 += elapsed
            completed.append((label, kind, t, angles, size, images, out))
        timings[label] = t0
    # Score after all independent predictions. Never mix cells with
    # different physical footprints when taking an intersection.
    inside = np.zeros((64, 64), bool)
    inside[8:-8, 8:-8] = True
    for label, angles, pitch, size, mode in CASES:
        group = [r for r in completed if r[0] == label]
        shared = inside & np.logical_and.reduce([r[-1]["valid"] for r in group])
        common = inside & np.logical_and.reduce(
            [r[-1]["valid"] for r in completed if r[2].gsd == pitch])
        errors = []
        for _, kind, t, _, _, images, out in group:
            truth = t.ground(kind)
            rim, floor = t.regions()
            z = out["mean_m"]
            dp = t.measure(np.where(shared, z, np.nan))
            dt = t.measure(np.where(shared, truth, np.nan))
            ok = bool(np.isfinite(dp) and np.isfinite(dt))
            errors.append(dp-dt)
            rows.append(dict(terrain=seed, case=label, world=kind, a=angles[0], b=angles[1],
                             gsd_m=pitch, half_range_m=size, backend=mode,
                             gain_ratio=out["gains"][0]/out["gains"][1],
                             leverage=out["leverage"], delta_px_m=out["disparity_px_per_m"],
                             coverage=out["valid"][inside].mean(),
                             conservative=out["valid_all_depth"][inside].mean(),
                             shared_coverage=shared[inside].mean(),
                             rim_coverage=shared[rim].mean(), floor_coverage=shared[floor].mean(),
                             shared_init_mae_m=mae(out["init_mean_m"], truth, shared),
                             shared_mae_m=mae(z, truth, shared),
                             common_coverage=common[inside].mean(),
                             common_mae_m=mae(z, truth, common),
                             D_true_m=dt if ok else None, D_m=dp if ok else None,
                             D_ae_m=abs(dp-dt) if ok else None, L_m=None,
                             observation_sha=sha(images), prediction_sha=sha(out["height_m"]),
                             shared_sha=sha(shared), common_sha=sha(common)))
        p, m, _ = errors
        if np.isfinite(p-m):
            rows[-3]["L_m"] = abs(p-m)
    return rows, timings


def run(seed, path):
    torch.set_num_threads(1)
    path.mkdir(parents=True, exist_ok=False)
    run = dict(files=fingerprint(), seed=seed, steps=STEPS, threads=torch.get_num_threads(),
               torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
               python=sys.version.split()[0], device="cpu", reports={})
    if seed == 3:
        rows, run["analytic_seconds"] = analytic_cases()
        run["reports"]["analytic.csv"] = write_csv(path / "analytic.csv", rows)
        run["same_repeat_equal"] = True
    rows, run["world_seconds"] = worlds(seed)
    name = f"worlds{seed}.csv"
    run["reports"][name] = write_csv(path / name, rows)
    write_json(path / f"run{seed}.json", run)
    print(seed, len(rows), "worlds, seconds", round(sum(run["world_seconds"].values()), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("develop", "seal", "review"))
    parser.add_argument("--tag", default="first")
    args = parser.parse_args()
    if not args.tag.isalnum():
        parser.error("tag must be alphanumeric")
    if args.phase == "seal":
        seal()
    else:
        run(3 if args.phase == "develop" else 9, HERE / "outputs" / (args.phase + args.tag))
