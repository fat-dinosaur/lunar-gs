"""Frozen comparison of inverse sampling and forward splatting. Synthetic only."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from relief_update import study as original
from relief_update import refine as forward
from relief_inverse import refine
from relief_inverse.phase import phase_rows

EXTRA = [(seed, "fine97", dict(n=97, quant_px=.0625, initial_sd=.05))
         for seed in (613, 919)]
TESTS = [*original.TESTS, *EXTRA]
METHODS = {
    "initial": {"steps": 0},
    "prior": {"photo": False},
    "gs": {},
    "joint": {"method": "joint"},
    "pair": {},
    "linear": {"kernel": "linear"},
    "sinc": {"kernel": "sinc"},
    "quad": {"kernel": "quad"},
    "difference": {"method": "difference"},
    "wrong": {"mismatch": True},
}


def spec():
    local = ["__init__.py", "relief_inverse.py", "phase.py", "test_inverse.py",
             "study.py", "plan.md"]
    files = {name: original.digest(HERE/name) for name in local}
    sealed = json.loads((original.HERE / "lock.json").read_text(encoding="utf8"))
    if original.spec() != sealed:
        raise RuntimeError("frozen synthetic GS reference changed")
    files["forward_lock"] = original.digest(original.HERE / "lock.json")
    return json.loads(json.dumps(dict(files=files, methods=METHODS,
                                      steps=original.STEPS, tests=TESTS)))


def one(seed, label, options, repeat):
    images, init, slopes, truth, desc = original.make(seed, **options)
    before = [original.sha(a) for a in (images, init, slopes)]
    for a in (images, init, slopes):
        a.setflags(write=False)
    solutions, times = {}, {}
    for method, config in METHODS.items():
        fn = forward if method in ("gs", "initial", "prior") else refine
        start = time.perf_counter()
        result = fn(images, init, slopes, original.PITCH, **({"steps":original.STEPS} | config))
        times[method] = time.perf_counter()-start
        solutions[method] = result
        np.testing.assert_array_equal(result["init_m"], init)
        m = ~result["valid"]
        np.testing.assert_array_equal(result["residual_m"][m], init[m])
        if np.abs(result["delta_m"]).max() > 2.50001 or np.abs(result["residual_m"]).max() > 60:
            raise RuntimeError("outside locked bounds")
        if repeat and method in ("pair", "joint"):
            check = fn(images, init, slopes, original.PITCH, **config)
            for key in result:
                np.testing.assert_array_equal(check[key], result[key])
    if before != [original.sha(a) for a in (images, init, slopes)]:
        raise RuntimeError("mutated input")
    base = solutions["gs"]
    fixed = np.zeros_like(init, bool)
    fixed[10:-10, 10:-10] = True
    common = fixed.copy()
    for name, pred in solutions.items():
        for key in ("gain", "bias", "valid"):
            np.testing.assert_array_equal(pred[key], base[key])
        common &= pred["usable"] & pred.get("matched", True)
    if not common.any():
        raise RuntimeError("no common pixels")
    rows = []
    for method, pred in solutions.items():
        z = pred["residual_m"]
        row = dict(seed=seed, case=label, n=len(init), method=method, seconds=times[method],
                   multi0=desc["multi_ray"][0], multi1=desc["multi_ray"][1],
                   valid=pred["valid"][fixed].mean(), usable=pred["usable"][fixed].mean(),
                   matched=pred.get("matched", pred["valid"])[fixed].mean(),
                   common=common[fixed].mean(), **original.summary(z, truth, fixed, common),
                   images_sha=before[0], init_sha=before[1], slopes_sha=before[2],
                   valid_sha=original.sha(pred["valid"]), common_sha=original.sha(common),
                   exposure_sha=original.sha(np.stack((pred["gain"], pred["bias"]))),
                   dem_sha=original.sha(z))
        rows.append(row)
    return rows


def run(tag):
    torch.set_num_threads(1)
    if spec() != json.loads((HERE/"lock.json").read_text(encoding="utf8")):
        raise RuntimeError("benchmark or sources changed")
    dest = HERE/"outputs"/tag
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    phase = phase_rows()
    with (dest/"phase.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(phase[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(phase)
    repeats = []
    with (dest/"results.csv").open("x", encoding="utf8", newline="") as stream:
        for i, (seed, label, cfg) in enumerate(TESTS):
            repeat = i in (0, 16, 17)
            rows = one(seed, label, cfg, repeat)
            if repeat:
                repeats.append([seed, label])
            if i == 0:
                writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(i+1, seed, label, round(time.perf_counter()-start, 2), flush=True)
    original.write_json(dest/"run.json", dict(
        lock_sha256=original.digest(HERE/"lock.json"),
        outputs={p:original.digest(dest/p) for p in ("phase.csv", "results.csv")},
        repeats=repeats, seconds=time.perf_counter()-start, torch=str(torch.__version__),
        device="cpu", threads=torch.get_num_threads(), python=sys.version.split()[0],
        numpy=np.__version__, scipy=scipy.__version__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("seal", "run"))
    cli.add_argument("--tag", default="first")
    args = cli.parse_args()
    if not args.tag.isalnum():
        cli.error("tag must be alphanumeric")
    if args.phase == "seal":
        original.write_json(HERE/"lock.json", spec())
    else:
        run(args.tag)
