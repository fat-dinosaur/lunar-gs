"""Regenerate the development-only table. No dataset paths or cache inputs."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import scipy
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from lunargs import pyramid


SEEDS = (3, 9)
VIEWS = ("wide", "narrow", "four", "eight")
KINDS = ("P", "M")
FIELDS = {"scan": "init_m", "frozen": "init_mean_m", "center": "centers_m", "final": "mean_m"}


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _sources():
    # In the topic worktree, import only the standalone main-project
    # simulator by filename. Avoid package initializers and output folders.
    root = HERE.parents[4] if HERE.parents[2].name == "worktrees" else HERE.parents[1]
    protocol = root / "06_实验与结果/protocols/E001.json"
    scene = root / "05_算法代码/src/lunargs/scene.py"
    cfg = json.loads(protocol.read_text(encoding="utf-8"))
    if cfg["id"] != "E001" or set(cfg["roles"]["development"]) != {"texture-3", "texture-9"}:
        raise ValueError("unexpected protocol or development split")
    # No other split is passed to the simulator.
    del cfg["roles"]
    spec = importlib.util.spec_from_file_location("development_scene", scene)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    paths = (protocol, scene, Path(pyramid.__file__), Path(__file__))
    return cfg, module.Patch, {p.name: _hash(p.read_bytes()) for p in paths}


def _rmse(error):
    return float(np.sqrt(np.square(error, dtype=np.float64).mean()))


def _score(patch, kind, images, cfg, out):
    # No ground, region mask or target size enters fit_scene.
    truth = patch.ground(kind)
    margin = cfg["margin_px"]
    roi = np.zeros_like(truth, dtype=bool)
    roi[margin:-margin, margin:-margin] = True
    valid = roi & (out["opacity"] >= cfg["opacity_threshold"])
    for key in FIELDS.values():
        valid &= np.isfinite(out[key])
    if not valid.any():
        raise ArithmeticError("empty common region")
    scores = dict(valid_count=int(valid.sum()), target_count=int(roi.sum()),
                  truth_depth_m=float(patch.measure(truth)),
                  image_rmse=_rmse((out["fitted"] - images)[:, roi]))
    for stage, key in FIELDS.items():
        estimate = out[key].astype(np.float64)
        diff = (estimate - truth)[valid]
        depth = patch.measure(np.where(valid, estimate, np.nan), cfg["require_region_fraction"])
        if not np.isfinite(depth):
            raise ArithmeticError("insufficient rim or floor coverage")
        scores[stage + "_depth_m"] = float(depth)
        scores[stage + "_rmse_m"] = _rmse(diff)
        scores[stage + "_bias_m"] = float(diff.mean())
    return scores


def _cases(cfg, patch_cls, ablate):
    for view, diameter, texture in itertools.product(VIEWS, cfg["diameter_m"], SEEDS):
        patch = patch_cls.make(cfg, texture, diameter)
        angles = cfg["views"][view]
        for kind in KINDS:
            noise_seed = 1000 + texture
            images = patch.image_stack(kind, angles, noise_sd=cfg["noise_sd"], noise_seed=noise_seed)
            variants = {"full": {}}
            if ablate:
                # Exploratory sensitivity to angular leverage. The default
                # solver and all other parameters stay fixed across cases.
                leverage = float(np.std(np.sin(np.deg2rad(angles))))
                variants["angular"] = {"smooth_weight": 0.0015 * leverage}
            if ablate and view == "wide" and diameter == 8:
                variants.update({"scan_only": {"steps": 0}, "gray_only": {"refine_geometry": False},
                                 "one_level": {"levels": (1,)}, "uniform": {"adaptive": False}})
            for label, changes in variants.items():
                kwargs = dict(steps=cfg["steps"], seed=cfg["fits"][0], device="cpu",
                              chunk_rows=cfg["chunk_rows"], noise_sd=cfg["noise_sd"],
                              detector_sigma_px=cfg["detector_sigma_px"], **cfg["stereo"])
                kwargs.update(changes)
                start = time.perf_counter()
                out = pyramid.fit_scene(images, angles, cfg["gsd_m"], **kwargs)
                seconds = time.perf_counter() - start
                if label in ("scan_only", "gray_only"):
                    np.testing.assert_array_equal(out["mean_m"], out["init_mean_m"])
                scores = _score(patch, kind, images, cfg, out)
                strength = kwargs.get("smooth_weight", pyramid._Options().smooth_weight)
                yield dict(view=view, diameter_m=diameter, texture=texture, kind=kind,
                           variant=label, smooth_weight=strength, seconds=round(seconds, 5), **scores,
                           images_sha256=_hash(images.tobytes()),
                           mean_sha256=_hash(out["mean_m"].tobytes()))


def summarize(rows, variant):
    """Equal weight per paired case, including both independent textures."""
    for view in (*VIEWS, "all"):
        for kind in KINDS:
            cases = [r for r in rows if r["variant"] == variant and r["kind"] == kind
                     and (view == "all" or r["view"] == view)]
            metrics = dict(view=view, kind=kind, cases=len(cases))
            for stage in FIELDS:
                errors = [r[stage + "_depth_m"] - r["truth_depth_m"] for r in cases]
                metrics[stage + "_depth_mae_m"] = float(np.mean(np.abs(errors)))
                metrics[stage + "_mean_rmse_m"] = float(np.mean([r[stage + "_rmse_m"] for r in cases]))
            yield metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", required=True, help="new directory name under outputs/")
    parser.add_argument("--ablate", action="store_true",
                        help="test angular weighting and four controls on wide 8 m")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.save):
        parser.error("please give a simple output name")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    cfg, patch_cls, hashes = _sources()
    directory = HERE / "outputs" / args.save
    directory.mkdir(parents=True, exist_ok=False)
    begin = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    with (directory / "cases.csv").open("w", encoding="utf-8", newline="") as f:
        for row in _cases(cfg, patch_cls, args.ablate):
            if not rows:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            f.flush()
    try:
        import psutil
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    except ImportError:
        peak = None
    record = dict(start_utc=begin, end_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  os=platform.system() + " " + platform.version(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
                  device="cpu", threads=torch.get_num_threads(), source_sha256=hashes,
                  solver_defaults=asdict(pyramid._Options()), steps=cfg["steps"], seed=cfg["fits"][0],
                  texture_seeds=SEEDS, noise_seeds=[1000 + s for s in SEEDS],
                  peak_process_MiB=None if peak is None else round(peak / 2**20, 2),
                  cases_sha256=_hash((directory / "cases.csv").read_bytes()),
                  calls=len(rows), fit_seconds=sum(r["seconds"] for r in rows),
                  metrics=list(summarize(rows, "full")))
    if args.ablate:
        record["angular"] = list(summarize(rows, "angular"))
    text = json.dumps(record, allow_nan=False, indent=2) + "\n"
    (directory / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(rows)} fits in {record['fit_seconds']:.2f}s, peak {record['peak_process_MiB']} MiB")


if __name__ == "__main__":
    main()
