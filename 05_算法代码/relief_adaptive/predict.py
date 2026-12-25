"""Predict from scrambled inputs only. Never import the scene generator or evaluator."""
import sys
import time
import platform
import numpy as np
import scipy
import torch

from protocol import (HERE, NAMES, check, verify, hashes, save_table,
                      save_json, sources, committed, digest)
from relief_adaptive.adaptive import METHODS, compare


def run(split):
    torch.set_num_threads(1)
    folder = verify(split)
    out = folder/"arrays"
    out.mkdir(exist_ok=False)
    items = sorted((folder/"inputs").glob("*.npz"))
    check(len(items) == (18 if split == "dev" else 108), "size")
    start = time.perf_counter()
    rows = []
    for i, path in enumerate(items):
        with np.load(path, allow_pickle=False) as f:
            check(tuple(f.files) == NAMES, "only permitted inputs")
            arrays = {k: f[k] for k in NAMES}
        before = hashes(arrays)
        for a in arrays.values():
            a.setflags(write=False)
        t0 = time.perf_counter()
        result = compare(*arrays.values())
        seconds = time.perf_counter()-t0
        check(hashes(arrays) == before, "input changed")
        if i == 0:
            again = compare(*arrays.values())
            check(hashes(again) == hashes(result), "nondeterministic")
        check(np.array_equal(result["initial"], arrays["init"]), "initial")
        for method in METHODS:
            pred = result[method]
            check(np.isfinite(pred).all() and np.max(np.abs(pred)) <= 60., "bounds")
            check(np.max(np.abs(pred-arrays["init"])) <= 2.50001, "update")
        check(not ({"synth", "evaluate"} & set(sys.modules)), "process isolation")
        np.savez(out/path.name, **result)
        rows.append(dict(case=path.stem, seconds=seconds, **before, **hashes(result)))
        if (i+1) % 6 == 0:
            print(split, i+1, "elapsed", round(time.perf_counter()-start, 2), flush=True)
    path = HERE/(split+"_predictions.csv")
    save_table(path, rows)
    save_json(HERE/(split+"_run.json"), dict(
        split=split, n=len(rows), methods=METHODS, seconds=time.perf_counter()-start,
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        scipy=scipy.__version__, device="cpu", threads=torch.get_num_threads(),
        repeat=rows[0]["case"], manifest_sha256=digest(path),
        freeze_commit=committed(HERE/"lock.json") if split == "blind" else None,
        sources=sources() if split == "blind" else None))


if __name__ == "__main__":
    run(sys.argv[1])
