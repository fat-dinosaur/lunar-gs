"""QP01 verification. All data generated here; no observation files are accepted."""
from fractions import Fraction
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

from checks import counterexamples, long_checks, validation
from oracle import oracle_checks

ROOT = Path(__file__).resolve().parent
SOURCES = ("protocol.md", "paired.py", "oracle.py", "checks.py", "run.py")


def serialize(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def main():
    if not __debug__:
        raise ValueError("assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    result = dict(scope="synthetic only", sign="loss(B) - loss(A)",
                  python=platform.python_version(), numpy=np.__version__)
    result["source_sha256_lf"] = {
        name: hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in SOURCES
    }
    for fun in (validation, counterexamples, oracle_checks, long_checks):
        result[fun.__name__] = fun()
        print(fun.__name__, "OK")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=serialize)+"\n"
    target = ROOT/"evidence.json"
    if args.save:
        target.write_text(payload, encoding="utf-8", newline="\n")
    else:
        assert json.loads(target.read_text(encoding="utf-8")) == json.loads(payload)
    print("QP01", "saved" if args.save else "verified")


if __name__ == "__main__":
    main()
