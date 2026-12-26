"""E010 image-only fitting and idempotent sealing. No generator or private inventory imports."""
from argparse import ArgumentParser
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

import archive as a

from identifiability import initial, methods_for, solve


def bucket(mode, worker, workers):
    a.expect(1 <= workers <= 4 and 0 <= worker < workers, "invalid worker assignment")
    return a.keys(mode)[worker::workers]


def calculate(data, identity):
    """No ID, role, target or grouping information enters a solve."""
    angle = identity["angle_deg"]
    expected = a.METHODS if angle == 0 else a.METHODS[:-1]
    a.expect(methods_for(data["slopes"]) == expected, "wrong camera-specific method list")
    outputs = {k: [] for k in a.OUTPUTS}
    times = []
    init = {k: initial(a.N, a.GSD, k) for k in a.INIT}
    init_ids = {k: a.array_digest(x) for k, x in init.items()}
    for name, method, intercept in a.order(angle):
        fit = solve(data["image"], init[name], data["slopes"], float(data["spacing_m"]),
                    method=method, steps=40, layer_intercept=intercept)
        a.expect(fit["method"] == method and init_ids[name] == a.array_digest(init[name]),
                 "method or initial condition changed")
        for k in outputs:
            outputs[k].append(fit[k])
        times.append(dict(init=name, method=method, layer_intercept=intercept,
                          seconds=fit["seconds"]))
    a.expect(a.identity(data) == identity, "input mutation")
    return {k: np.stack(v) for k, v in outputs.items()}, times


def run(public, root, mode, input_sha, worker=0, workers=1):
    assigned = bucket(mode, worker, workers)
    a.separate(public, root)
    settings = a.job(mode, input_sha)
    index = a.index(public, mode, input_sha, exported=True)
    a.expect(not (root/"prediction.json").exists(), "already sealed")
    for folder in ("cases", "timing"):
        a.clean(root/folder).mkdir(parents=True, exist_ok=True)
    for k in assigned:
        path = a.clean(root/"cases"/k)
        data, identity = a.read_input(public, k, index[k])
        b = a.binding(settings, k, index[k], identity)
        path.mkdir(exist_ok=True)
        if (path/"receipt.json").exists():
            a.load(path, settings, k, reference=b)
            status = "verified"
        else:
            a.expect(all(x.name.removesuffix(".part") in a.FILES for x in path.iterdir()),
                     "unexpected unfinished case")
            results, times = calculate(data, identity)
            digest = a.store(path, b, results)
            a.load(path, settings, k, digest, reference=b)
            # Optional, local, non-scientific logs. No clock enters the receipt or solutions.
            a.persist(root/"timing"/(k+".json"), a.encoded(times))
            status = "saved"
        print(k, status, flush=True)
    a.expect(a.job(mode, input_sha) == settings, "sources changed during prediction")


def seal(public, root, mode, input_sha):
    a.separate(public, root)
    settings = a.job(mode, input_sha)
    index = a.index(public, mode, input_sha, exported=True)
    folder = a.clean(root/"cases")
    a.files(folder, a.keys(mode))
    a.expect({p.name for p in root.iterdir()} <= {"cases", "timing", "prediction.json",
                                                 "prediction.json.part"}, "unexpected package file")
    records = []
    for k in a.keys(mode):
        _, identity = a.read_input(public, k, index[k])
        b = a.binding(settings, k, index[k], identity)
        record, _ = a.load(folder/k, settings, k, reference=b)
        records.append(record)
    ledger = a.encoded(a.manifest(settings, records))
    a.expect(len(ledger) < 1_800_000 and a.job(mode, input_sha) == settings, "invalid seal")
    return a.persist(root/"prediction.json", ledger)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input_sha256")
    parser.add_argument("action", choices=("predict", "seal"))
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    opt = parser.parse_args()
    params = (a.clean(opt.public), a.clean(opt.out), "demo" if opt.demo else "formal",
              a.pin(opt.input_sha256))
    if opt.action == "predict":
        run(*params, opt.worker, opt.workers)
    else:
        a.expect((opt.worker, opt.workers) == (0, 1), "cannot seal a subset")
        print(seal(*params))
