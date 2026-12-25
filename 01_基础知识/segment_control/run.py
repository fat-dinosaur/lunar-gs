"""Self-contained SC01 replay. No observation inputs are accepted."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import scipy

from examples import grid, simple
from verify import continuous_checks, random_checks, rejected

ROOT = Path(__file__).resolve().parent
SOURCES = ("protocol.md", "closure.py", "bounds.py", "certify.py", "continuous.py",
           "examples.py", "verify.py", "run.py")


def main():
    if not __debug__:
        raise ValueError("do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = dict(kind="synthetic only", seed=27031,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    result["source_sha256_lf"] = {
        k: hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for k in SOURCES
    }
    for fun in (rejected, simple, random_checks, continuous_checks, grid):
        start = perf_counter()
        result[fun.__name__] = fun()
        print(fun.__name__, "OK", round(perf_counter()-start, 3), "s")
    out = ROOT/"evidence.json"
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    if args.save:
        out.write_text(payload, encoding="utf-8", newline="\n")
    else:
        assert json.loads(out.read_text(encoding="utf-8")) == json.loads(payload)
    print("SC01", "saved" if args.save else "verified")


if __name__ == "__main__":
    main()
