"""Acquire a small, read-only-on-replay ledger of SciPy answers for artificial problems."""
import csv
import io
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contrast import FIRST, OLD, cases, model, numerical, binary, require


def encode(status, f, x, t):
    if status != "ok":
        return ""
    # Hexadecimal big-endian binary64, in order fun, x[0:n], t.
    return struct.pack(">"+str(len(x)+2)+"d", f, *x, t).hex()


def decode(n, status, data):
    require(status in ("ok", "infeasible", "empty"), "unknown status")
    if status != "ok":
        require(not data, "unexpected values")
        return None, None, None
    numbers = struct.unpack(">"+str(n+2)+"d", bytes.fromhex(data))
    values = tuple(map(binary, numbers))
    return values[0], values[1:-1], values[-1]


def fresh():
    import scipy
    sys.path.insert(0, str(OLD))
    import lp_check
    batch = cases()
    require(len(batch) == FIRST["boxes"] and batch == list(lp_check.cases()), "generator")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(("trial", "high", "status", "binary64_be"))
    for k, (rows, bounds) in enumerate(batch):
        for side in (0, 1):
            state = numerical(model(rows, bounds, side))
            w.writerow((k, side, state[0], encode(*state)))
    print("SciPy", scipy.__version__, "threads=1", len(batch)*2)
    return out.getvalue().encode("ascii")


if __name__ == "__main__":
    ref = HERE/"points.csv"
    if sys.argv[1:] == ["--first"]:
        with ref.open("xb") as f:
            f.write(fresh())
    elif not sys.argv[1:]:
        require(ref.read_bytes() == fresh(), "SciPy response differs from captured run")
        print("Matched all saved primal points, statuses and objective values.")
    else:
        raise SystemExit("usage: capture.py [--first]")
