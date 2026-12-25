"""Reproduce RG01 using only independent mathematical models and synthetic arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import scipy

import camera
import information
import layers
import moments


ROOT = Path(__file__).resolve().parent


def compute():
    files = ("protocol.md", "supplement.md", "layers.py", "information.py",
             "camera.py", "moments.py", "run.py")
    digests = {f: hashlib.sha256((ROOT/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for f in files}
    return dict(role="RG01 synthetic only", numpy=np.__version__, scipy=scipy.__version__,
                sha256_lf=digests, finite=layers.finite_trials(), continuum=layers.continuum(),
                counterexamples=layers.examples(), elimination=information.trials(),
                degeneracies=information.degeneracies(), higher_order=information.higher_order(),
                camera=camera.camera_trials(), moments=moments.cases())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required. Do not use -O.")
    result = compute()
    data = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n"
    target = ROOT/"evidence.json"
    if args.save:
        target.write_text(data, encoding="utf-8", newline="\n")
    print("checks passed; computed evidence sha256", hashlib.sha256(data.encode()).hexdigest())
    print("stored JSON identical", target.exists() and data == target.read_text(encoding="utf-8"))
    for angle, stats in result["camera"].items():
        check = stats["bounded"]
        print(angle, "fixed", stats["fixed_loss"], "bounded fraction", check["fraction"],
              "primal dual abs gap", abs(check["upper"]-check["lower"]))
    print("moment errors", result["moments"]["max_errors_raw_row_both"])


if __name__ == "__main__":
    main()
