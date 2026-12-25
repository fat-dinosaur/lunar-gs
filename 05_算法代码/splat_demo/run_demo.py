"""Reproduce a CPU-only development diagnostic. See README.md beside this file."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from lunargs import splat
from scene import observations, reference


ANGLES = (-24., 0., 24.)
GSD_M = 1.0
SEED = 17
STEPS = 100
ESTIMATORS = ("mean_m", "median_m", "mode_m")
# Revisit the wider, black-background starting configuration.
WIDE_BLACK = dict(sigma_xy_px=0.60, sigma_z_px=0.24, init_opacity_logit=2.6,
                  background=0.0, smooth_weight=0.003, chunk_rows=8)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _rmse(error):
    return float(np.sqrt(np.mean(np.square(error, dtype=np.float64))))


def _slope(heights):
    dy, dx = np.gradient(heights, GSD_M)
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def _evaluate(result, truth, floor, rim):
    target = np.zeros_like(truth, dtype=bool)
    target[4:-4, 4:-4] = True
    valid = result["opacity"] >= 0.5
    for key in ESTIMATORS:
        valid &= np.isfinite(result[key])
    joint = target & valid
    # Slopes need valid neighbors for central differences on both axes.
    slope_mask = joint.copy()
    for axis in (0, 1):
        slope_mask &= np.roll(valid, 1, axis) & np.roll(valid, -1, axis)
    if not (joint.any() and slope_mask.any() and (joint & rim).any() and (joint & floor).any()):
        raise ValueError("insufficient common support to compute all diagnostics")

    def pit(z):
        return float(np.mean(z[joint & rim]) - np.mean(z[joint & floor]))

    stats = {}
    for key in ("zero", *ESTIMATORS):
        z = np.zeros_like(truth) if key == "zero" else result[key].astype(np.float64)
        err = (z - truth)[joint]
        stats[key] = {
            "mae_m": float(np.abs(err).mean()), "rmse_m": _rmse(err),
            "bias_m": float(err.mean()), "pit_depth_abs_error_m": abs(pit(z) - pit(truth)),
            "slope_mae_deg": float(np.abs(_slope(z) - _slope(truth))[slope_mask].mean()),
        }
    metrics = {
        "target_count": int(target.sum()), "common_count": int(joint.sum()),
        "coverage_percent": float(100 * joint.sum() / target.sum()),
        "slope_count": int(slope_mask.sum()), "floor_count": int((joint & floor).sum()),
        "rim_count": int((joint & rim).sum()), "reference_pit_depth_m": pit(truth),
        "mean_opacity": float(result["opacity"][joint].mean()),
        "mean_spread_m": float(result["spread_m"][joint].mean()),
        "median_mode_different_count": int(((result["median_m"] != result["mode_m"]) & joint).sum()),
        "estimators": stats,
    }
    return metrics, joint, slope_mask


def _peak_mib():
    try:
        import psutil
    except ImportError:
        return None
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    return None if peak is None else round(peak / 2**20, 2)


def run(n, wide_black):
    torch.set_num_threads(min(3, torch.get_num_threads()))
    opt = WIDE_BLACK if wide_black else {}
    images = observations(n, ANGLES)
    start = time.perf_counter()
    result = splat.fit_scene(images, ANGLES, GSD_M, steps=STEPS, seed=SEED, **opt)
    seconds = time.perf_counter() - start
    peak = _peak_mib()
    initial = splat.fit_scene(images, ANGLES, GSD_M, steps=0, seed=SEED, **opt)
    # The reference and evaluation masks are built after both image-only calls.
    truth, floor, rim = reference(n, GSD_M)
    metrics, common, slope = _evaluate(result, truth, floor, rim)
    sources = [Path(splat.__file__), Path(__file__), HERE / "scene.py"]
    report = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": dict(os=platform.system() + " " + platform.version(),
                            python=platform.python_version(), numpy=np.__version__,
                            torch=torch.__version__, device="cpu", threads=torch.get_num_threads()),
        "source_sha256": {p.name: _digest(p.read_bytes()) for p in sources},
        "config": dict(size=n, angles_deg=ANGLES, gsd_m=GSD_M, steps=STEPS, seed=SEED,
                       **asdict(splat._Options(**opt))),
        "fit_seconds": round(seconds, 4), "process_peak_working_set_MiB": peak,
        "images_sha256": _digest(images.tobytes()),
        "reference_sha256": _digest(truth.tobytes()),
        "outputs_sha256": {k: _digest(v.tobytes()) for k, v in result.items()},
        "initial_image_rmse": _rmse(initial["fitted"] - images),
        "final_image_rmse": _rmse(result["fitted"] - images),
        **metrics,
    }
    arrays = dict(images=images, truth_m=truth, floor=floor, rim=rim,
                  common=common, slope_mask=slope, **result)
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(48, 64), default=48)
    parser.add_argument("--wide-black", action="store_true")
    parser.add_argument("--save", help="write to a new outputs/<name>/ beside this script")
    args = parser.parse_args()
    if args.save is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.save):
            parser.error("use a single name with letters, digits, underscores or hyphens")
        directory = HERE / "outputs" / args.save
        directory.mkdir(parents=True, exist_ok=False)
    report, arrays = run(args.size, args.wide_black)
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if args.save is not None:
        (directory / "summary.json").write_text(text, encoding="utf-8", newline="\n")
        np.savez_compressed(directory / "arrays.npz", **arrays)
    print(text, end="")


if __name__ == "__main__":
    main()
