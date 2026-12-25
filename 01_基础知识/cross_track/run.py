"""Reproduce CT01 using only the authorized, date-filtered position columns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import scipy

from examples import examples
from geometry import DAYS, load, summary, curvature
from noise import experiment
from threshold import thresholds

ROOT = Path(__file__).resolve().parent
SOURCES = ("protocol.md", "geometry.py", "score.py", "examples.py",
           "noise.py", "threshold.py", "run.py")


def fingerprint(name):
    return hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def convert(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def compare(x, y, loc="root"):
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise ValueError(loc)
        for k in x:
            compare(x[k], y[k], loc+"/"+k)
    elif isinstance(x, list):
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            compare(a, b, f"{loc}/{i}")
    elif isinstance(x, float):
        np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-8, err_msg=loc)
    elif x != y:
        raise ValueError(loc)


def main():
    if not __debug__:
        raise ValueError("assertions must remain enabled")
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--save", action="store_true", help="write the summary beside this script")
    args = ap.parse_args()
    passes = load(args.positions)
    records = {p.date: summary(p) for p in passes}
    assert tuple(records) == DAYS
    counts = [r["scales"]["6"]["chords"] for r in records.values()]
    ranks = [sum(r[key] for r in records.values()) for key in ("combined_rank", "full_invariant_rank")]
    assert counts == [43, 43, 35] and ranks == [142, 148]
    result = dict(scope="synthetic heights only", environment=dict(
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        source_sha256_lf={k: fingerprint(k) for k in SOURCES},
        positions_sha256={p.date: p.digest for p in passes}, geometry=records,
        directions=curvature(passes), paired=examples(passes), stochastic=experiment(passes),
        exploratory=thresholds(passes))
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=convert)+"\n"
    target = ROOT/"evidence.json"
    if args.save:
        target.write_text(payload, encoding="utf-8", newline="\n")
    else:
        compare(json.loads(target.read_text(encoding="utf-8")), json.loads(payload))
    print("CT01", "saved" if args.save else "verified", counts, ranks,
          "Monte Carlo", result["stochastic"]["repeats"])


if __name__ == "__main__":
    main()
