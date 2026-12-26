"""Paired checks on procedural worlds only. This program reads no saved reconstruction."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
MAIN = HERE.parents[4] if HERE.parents[2].name == "worktrees" else HERE.parents[1]
sys.path.insert(0, str(SRC))
from lunargs import pyramid, pyramid_batch


def _external(name):
    module = MAIN / "05_算法代码" / "src" / "lunargs" / (name + ".py")
    spec = importlib.util.spec_from_file_location("checked_" + name, module)
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


terrain = _external("terrain")
matching = _external("matching")
STEREO = dict(min_m=-3., max_m=3., step_m=.1)
FIT = dict(steps=100, seed=11, chunk_rows=32, detector_sigma_px=.65, noise_sd=.015)
WORLDS = "PMF"
GSD = .5


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def group(seed, angle):
    if seed != 3 and (seed != 9 or not verified()):
        raise ValueError("only development or a locked review")
    cases, images = [], []
    angles = [-angle, angle]
    for d, light, kind in itertools.product((8, 12), ("fixed", "change"), WORLDS):
        world = terrain.Terrain.make(seed, d)
        _, noisy = world.observe(kind, angles, noise_seed=(seed << 8) + d,
                                 sun_offsets_deg=[(0, 0), (4, 8) if light == "change" else (0, 0)])
        cases.append((world, light, kind))
        images.append(noisy.astype("<f4"))
    # Do not encode world order in batches.
    order = np.random.default_rng(181).permutation(len(cases))
    return [cases[i] for i in order], np.stack(images)[order], angles


def score(cases, angle, images, estimates):
    """Same support across all methods and worlds of one paired comparison."""
    rows, paired = [], []
    for d, light in itertools.product((8, 12), ("fixed", "change")):
        ids = {k: i for i, (t, l, k) in enumerate(cases) if t.diameter_m == d and l == light}
        assert set(ids) == set(WORLDS)
        t = cases[ids["P"]][0]
        interior = np.zeros((t.n, t.n), bool)
        interior[8:-8, 8:-8] = True
        valid = interior.copy()
        for z in estimates.values():
            for i in ids.values():
                valid &= np.isfinite(z[i])
        rim, floor = t.regions()
        if min(valid[rim].mean(), valid[floor].mean()) < .75:
            raise RuntimeError("insufficient common support, report failed comparison")
        support = dict(coverage=valid[interior].mean(), rim_coverage=valid[rim].mean(),
                       floor_coverage=valid[floor].mean(), mask_sha=sha(valid))
        base = dict(terrain=t.seed, angle=angle, diameter_m=d, light=light)
        for method, maps in estimates.items():
            errors = {}
            for k in WORLDS:
                z = maps[ids[k]].astype(float)
                truth = t.ground(k)
                actual, pred = (t.measure(np.where(valid, a, np.nan)) for a in (truth, z))
                errors[k] = pred - actual
                def ae(zone):
                    mask = valid & zone
                    return abs(np.median(z[mask]) - np.median(truth[mask]))
                rows.append(dict(**base, method=method, world=k, D_true_m=actual, D_m=pred,
                                 D_ae_m=abs(errors[k]), rim_ae_m=ae(rim), floor_ae_m=ae(floor),
                                 mae_m=np.abs(z[valid]-truth[valid]).mean(),
                                 native_coverage=np.isfinite(z[interior]).mean(), **support,
                                 image_sha=sha(images[ids[k]]), prediction_sha=sha(maps[ids[k]])))
            p, m, f = (errors[k] for k in WORLDS)
            paired.append(dict(**base, method=method, L_m=abs(p-m), signed_m=p-m,
                               P_ae_m=abs(p), M_ae_m=abs(m), F_ae_m=abs(f), MF_ae_m=abs(m-f),
                               mae_m=np.mean([row["mae_m"] for row in rows[-3:]]), **support))
    return rows, paired


def display(pairs):
    print("angle  d  light    method             L      P      M      F     MAE    all metres")
    for row in pairs:
        print("%+4d %3d  %-8s %-15s" % tuple(row[k] for k in ("angle", "diameter_m", "light", "method")),
              *(f"{row[k]:6.3f}" for k in ("L_m", "P_ae_m", "M_ae_m", "F_ae_m", "mae_m")))


OPTIONS = {
    "anchor": {"scan_anchor": True},
    "uniform": {"adaptive": False},
    "slope": {"order": 1},
    "slope_half": {"order": 1, "matched_cutoff": True},
    "unbalanced": {"balance": False},
    "curvature": {},
}


def fingerprint():
    paths = [Path(__file__), Path(terrain.__file__), Path(matching.__file__),
             HERE.parent / "tests" / "test_pyramid_curvature.py",
             *[SRC / "lunargs" / f"{name}.py" for name in ("pyramid", "pyramid_batch", "curvature")]]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def verified():
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf8"))
    if lock["files"] != fingerprint() or lock["methods"] != OPTIONS:
        raise RuntimeError("frozen source or rule mismatch")
    for name, digest in lock["development"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("development record mismatch")
    return True


def seal():
    files = ["worlds3.csv", "pairs3.csv", "run3.json", "plan.md"]
    digests = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    if json.loads((HERE / "run3.json").read_text(encoding="utf8"))["files"] != fingerprint():
        raise RuntimeError("run development with final sources first")
    lock = dict(files=fingerprint(), methods=OPTIONS, development=digests)
    with (HERE / "lock.json").open("x", encoding="utf8", newline="\n") as stream:
        print(json.dumps(lock, indent=2), file=stream)


def infer(images, angles):
    from lunargs import curvature
    predictions, timings, checks = {}, {}, {}

    def timed(method, fit):
        torch.cuda.synchronize()
        t = time.perf_counter()
        values = fit()
        torch.cuda.synchronize()
        timings[method] = time.perf_counter() - t
        return values

    predictions["robust"] = timed("robust", lambda: np.stack(
        [matching.estimate(im, angles, GSD, **STEREO)["height_m"] for im in images]))
    control = timed("pyramid", lambda: pyramid_batch.fit_scene_batch(images, angles, GSD, **FIT))
    predictions["pyramid"] = np.where(control["opacity"] >= .5, control["mean_m"], np.nan)
    predictions["init"] = control["init_m"]
    for name, cfg in OPTIONS.items():
        result = timed(name, lambda: curvature.fit_scene_batch(images, angles, GSD, **FIT, **cfg))
        np.testing.assert_array_equal(result["init_m"], control["init_m"])
        np.testing.assert_array_equal(result["init_mean_m"], control["init_mean_m"])
        predictions[name] = np.where(result["opacity"] >= .5, result["mean_m"], np.nan)
    predictions["init_mean"] = np.where(result["init_opacity"] >= .5, result["init_mean_m"], np.nan)
    predictions["centers"] = result["centers_m"]
    checks["candidate_sha"] = {k: sha(v) for k, v in result.items()}
    checks["initialization_exact"] = True
    checks["repeat_max_abs"] = {}
    # Test true sample isolation by reversing order and splitting a batch.
    other = timed("repeat", lambda: curvature.fit_scene_batch(images[::-1], angles, GSD,
                                                              max_batch=5, **FIT))
    for key, value in result.items():
        diff = np.abs(other[key][::-1] - value)
        checks["repeat_max_abs"][key] = float(diff.max())
        if not np.isfinite(diff).all():
            raise RuntimeError("nonfinite batch output")
    return predictions, timings, checks


def run(seed, tag):
    torch.set_num_threads(3)
    location = HERE / "outputs" / tag
    location.mkdir(parents=True, exist_ok=False)
    records, pairs = [], []
    metadata = dict(seed=seed, files=fingerprint(), fit=FIT, stereo=STEREO, methods=OPTIONS,
                    python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    threads=torch.get_num_threads(), device=torch.cuda.get_device_name(),
                    groups=[])
    torch.cuda.reset_peak_memory_stats()
    for a in (16, 4):
        cases, images, angles = group(seed, a)
        estimates, seconds, checks = infer(images, angles)
        rows, summary = score(cases, a, images, estimates)
        display([s for s in summary if s["method"] in ("robust", "curvature")])
        metadata["groups"].append(dict(angle=a, seconds=seconds, **checks))
        records.extend(rows)
        pairs.extend(summary)
    metadata["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    metadata["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
    metadata["reports"] = {}
    for key, data in [("worlds", records), ("pairs", pairs)]:
        path = location / f"{key}{seed}.csv"
        with path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        metadata["reports"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (location / f"run{seed}.json").open("x", encoding="utf8", newline="\n") as stream:
        print(json.dumps(metadata, indent=2, allow_nan=False), file=stream)
    print("peak MiB", metadata["peak_allocated_MiB"], metadata["peak_reserved_MiB"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("develop", "seal", "verify"))
    parser.add_argument("--tag", default="first")
    opts = parser.parse_args()
    if not opts.tag.isalnum():
        parser.error("tag must use letters/digits only")
    if opts.mode == "seal":
        seal()
    else:
        run(3 if opts.mode == "develop" else 9, opts.mode + opts.tag)
