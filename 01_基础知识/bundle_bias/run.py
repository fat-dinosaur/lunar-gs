"""Replay BB01 against the approved position tables. Only synthetic residuals."""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import examples
from geometry import load
from verify import validate, exhaustive, small

ROOT = Path(__file__).resolve().parent
SOURCES = ("protocol.md", "channel.py", "partitions.py", "geometry.py", "verify.py", "examples.py", "run.py")


def serial(x):
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def main():
    if not __debug__:
        raise ValueError("enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", type=Path, required=True)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    rows, info = load(args.geometry)
    result = dict(scope="frozen membership and weights, synthetic residuals only",
                  sign="weighted MAE(B) - weighted MAE(A)", geometry=info,
                  environment=dict(python=platform.python_version(), numpy=np.__version__))
    result["source_sha256_lf"] = {
        name: hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in SOURCES
    }
    for test in (validate, small, exhaustive):
        result[test.__name__] = test()
        print(test.__name__, "OK")
    result["geometry_trials"] = examples.run(rows)
    payload = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False, default=serial)+"\n"
    target = ROOT/"evidence.json"
    if args.save:
        target.write_text(payload, encoding="utf-8", newline="\n")
    else:
        assert json.loads(target.read_text(encoding="utf-8")) == json.loads(payload)
    print("BB01", "saved" if args.save else "verified")


if __name__ == "__main__":
    main()
