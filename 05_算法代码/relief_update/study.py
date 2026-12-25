"""Locked, generated-only relief benchmark. No external observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from relief_update import refine
from relief_update.simulate import make, PITCH

STEPS = 40
CASES = {
    "nominal": {},
    "affine": dict(lighting="affine"),
    "balanced": dict(slopes=((-0.15, -.20), (.15, .20))),
    "oblique": dict(slopes=((-0.12, .23), (.31, .11)), quant_px=.5),
    "weak": dict(slopes=((.13, -.02), (.22, .04)), quant_px=.25),
    "cliff": dict(cliff=True),
    "spatial": dict(cliff=True, lighting="spatial"),
    "precise": dict(quant_px=.0625, initial_sd=.05),
}
TESTS = [(seed, name, cfg) for seed in (211, 347) for name, cfg in CASES.items()]
TESTS.append((521, "large", dict(n=128, datum=28., lighting="affine")))
METHODS = {
    "initial": dict(steps=0),
    "gs": {},
    "prior_only": dict(photo=False),
    "no_anchor": dict(anchor=0.),
    "no_bend": dict(curvature=0.),
    "no_affine": dict(affine=False),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def spec():
    files = ("__init__.py", "relief_update.py", "test_relief.py", "simulate.py",
             "plan.md", "study.py")
    obj = dict(files={k: digest(HERE / k) for k in files}, steps=STEPS,
               tests=TESTS, methods=METHODS)
    return json.loads(json.dumps(obj))


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        print(json.dumps(obj, indent=2, allow_nan=False), file=stream)


def summary(estimate, truth, fixed, common):
    err = estimate-truth
    result = dict(mae_m=float(np.abs(err[fixed]).mean()),
                  bias_m=float(err[fixed].mean()),
                  p95_m=float(np.quantile(np.abs(err[fixed]), .95)),
                  max_point_m=float(np.abs(err[fixed]).max()),
                  common_mae_m=float(np.abs(err[common]).mean()) if common.any() else None)
    for sigma in (1., 1.5, 2.5):
        def spot(z):
            mu = gaussian_filter(z, sigma)
            sd = np.sqrt(np.maximum(gaussian_filter(z*z, sigma)-mu*mu, 0.))
            return mu, sd
        em, es = spot(estimate)
        tm, ts = spot(truth)
        suffix = str(int(sigma*PITCH))
        for name, x in (("level_ae", np.abs(em-tm)), ("sd_ae", np.abs(es-ts)),
                        ("sd_bias", es-ts), ("true_sd", ts), ("est_sd", es)):
            result[f"{name}_{suffix}m"] = float(x[fixed].mean())
    return result


def one(seed, case, options, repeat):
    images, init, slopes, truth, desc = make(seed, **options)
    images.setflags(write=False)
    init.setflags(write=False)
    slopes.setflags(write=False)
    start_hash = [sha(x) for x in (images, init, slopes)]
    outputs, times = {}, {}
    for name, switches in METHODS.items():
        start = time.perf_counter()
        out = refine(images, init, slopes, PITCH, **(dict(steps=STEPS) | switches))
        times[name] = time.perf_counter()-start
        np.testing.assert_array_equal(out["init_m"], init)
        np.testing.assert_array_equal(out["residual_m"][~out["valid"]], init[~out["valid"]])
        assert np.abs(out["residual_m"]).max() <= 60 and np.abs(out["delta_m"]).max() <= 2.50001
        outputs[name] = out
    np.testing.assert_array_equal(outputs["initial"]["residual_m"], init)
    if repeat:
        check = refine(images, init, slopes, PITCH, steps=STEPS)
        for key, array in outputs["gs"].items():
            np.testing.assert_array_equal(array, check[key])
    if start_hash != [sha(x) for x in (images, init, slopes)]:
        raise RuntimeError("input changed")
    fixed = np.zeros_like(init, bool)
    fixed[10:-10, 10:-10] = True
    common = fixed & np.logical_and.reduce([out["usable"] for out in outputs.values()])
    rows = []
    for name, out in outputs.items():
        prediction = out["residual_m"]
        rows.append(dict(seed=seed, case=case, n=len(init), method=name,
                         seconds=times[name], increment_m=desc["increment_m"],
                         multi0=desc["multi_ray"][0], multi1=desc["multi_ray"][1],
                         valid=out["valid"][fixed].mean(), usable=out["usable"][fixed].mean(),
                         common=common[fixed].mean(), updated=(np.abs(out["delta_m"][fixed])>1.e-6).mean(),
                         **summary(prediction, truth, fixed, common),
                         init_sha=start_hash[1], images_sha=start_hash[0], slopes_sha=start_hash[2],
                         common_sha=sha(common), dem_sha=sha(prediction)))
    return rows


def run(tag):
    torch.set_num_threads(1)
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf8"))
    if spec() != lock:
        raise RuntimeError("locked file or benchmark configuration changed")
    folder = HERE / "outputs" / tag
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "results.csv"
    t0 = time.perf_counter()
    with path.open("x", newline="", encoding="utf8") as stream:
        for idx, (seed, case, options) in enumerate(TESTS):
            rows = one(seed, case, options, idx in (0, len(TESTS)-1))
            if idx == 0:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(idx+1, seed, case, round(time.perf_counter()-t0, 2), flush=True)
    write_json(folder / "run.json",
               dict(python=sys.version.split()[0], numpy=np.__version__,
                    scipy=scipy.__version__, torch=str(torch.__version__),
                    device="cpu", threads=torch.get_num_threads(),
                    lock_sha256=digest(HERE / "lock.json"), results_sha256=digest(path),
                    repeats_equal=[TESTS[0][:2], TESTS[-1][:2]],
                    wall_seconds=time.perf_counter()-t0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("seal", "run"))
    parser.add_argument("--tag", default="first")
    args = parser.parse_args()
    if not args.tag.isalnum():
        parser.error("tag must be alphanumeric")
    if args.phase == "seal":
        write_json(HERE / "lock.json", spec())
    else:
        run(args.tag)
