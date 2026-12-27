"""One CPU, no assets. Default compares against the archived deterministic values."""
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import psutil
import spectra
import witness


def compare(actual, ref, key="root"):
    if isinstance(actual, dict):
        if actual.keys() != ref.keys():
            raise AssertionError(key)
        for k in actual:
            compare(actual[k], ref[k], key + "." + k)
    elif isinstance(actual, list):
        for i, (a, b) in enumerate(zip(actual, ref, strict=True)):
            compare(a, b, f"{key}[{i}]")
    elif isinstance(actual, float):
        # Analytic assertions in each computation are additional to this portability tolerance.
        if not np.isfinite(actual) or abs(actual-ref) > 5e-10 + 1e-9*abs(ref):
            raise AssertionError((key, actual, ref))
    elif actual != ref:
        raise AssertionError(key)


def verify(table, name, record):
    path = HERE / name
    raw = json.dumps(table, allow_nan=False, indent=2) + "\n"
    if record:
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(raw)
    else:
        compare(json.loads(raw), json.loads(path.read_text(encoding="ascii")))
    print(name, "created" if record else "reproduced")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--record"]):
        raise SystemExit("run.py [--record]")
    record = bool(sys.argv[1:])
    start = perf_counter()
    analytic = spectra.main()
    mid = perf_counter()
    exact = witness.main()
    end = perf_counter()
    verify(analytic, "linear.json", record)
    verify(exact, "witness.json", record)
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    stats = dict(python=platform.python_version(), numpy=np.__version__,
                 linear_s=mid-start, nonlinear_s=end-mid,
                 peak_MiB=peak/2**20 if peak is not None else None)
    print(stats)
    if record:
        verify(stats, "cost.json", record)
