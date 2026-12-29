"""Common array encoding and immutable result checks. No scene data or labels."""
import csv
import io
import os
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
CACHE = HERE.parents[2] / "local" / "R290"
BASE = ("none", "box2", "tent2", "gauss1", "gauss2")
SIDE = ("left", "right", "trim", "front", "reverse", "guard", "wide")
NEW = ("witness", "panel", "unseen", "free")
ARMS = BASE + SIDE + NEW
AUX = ("xyz", "cov", "eye")
if not __debug__:
    raise RuntimeError("enable assertions")
for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    if os.getenv(setting) != "1":
        raise RuntimeError(f"set {setting}=1 before launch")


def check_file(relative, reference):
    data = (HERE.parent / relative).read_bytes().replace(b"\r\n", b"\n")
    assert sha256(data).hexdigest() == reference, relative


def digest(*arrays):
    h = sha256()
    for value in arrays:
        h.update(np.asarray(value, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def signature(data, names):
    h = sha256()
    for name in sorted(names):
        h.update(name.encode("ascii"))
        h.update(np.asarray(data[name], dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def publish(name, rows):
    """Write a fresh local replay. Existing public reference must match exactly."""
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for r in rows:
        out.writerow({k: f"{x:.10f}" if isinstance(x, (float, np.floating)) else x
                      for k, x in r.items()})
    data = buf.getvalue().encode("utf8")
    (CACHE / name).write_bytes(data)
    if (HERE / name).exists():
        assert (HERE / name).read_bytes().replace(b"\r\n", b"\n") == data, name
    print(name, len(rows), sha256(data).hexdigest())


def peak():
    try:
        from psutil import Process
        rss = Process().memory_info().peak_wset / 2**20
    except (ImportError, AttributeError):
        print("peak working set unavailable")
    else:
        print(f"peak working set {rss:.1f} MiB")
        assert rss < 1024
