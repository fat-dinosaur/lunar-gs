"""Read-only black-box probe of filters.violations, deliberately separate from the proofs."""
from fractions import Fraction as Q
from pathlib import Path
import sys
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"01_基础知识"/"psf_plane"))
if sys.argv[1:] == ["--fix"]:
    from candidate import violations
else:
    from filters import violations


def normal(x):
    return Q(int(x.numerator), int(x.denominator))


def row(integer):
    a, b = 2**20-1, 2**20+1
    u, v = (Q(integer(i), integer(2*i+1)) for i in (a, b))
    seq = [u]*9
    seq[5] = v
    if any(abs(normal(s)-Q(1, 2)) >= Q("0.00001") for s in seq):
        raise AssertionError("invalid constant witness")
    return [seq]


def inspect(matrix):
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        hits = list(violations(matrix, matrix, 4, "0.00001"))
    for name, s, j, i, v, limit in hits:
        v, limit = normal(v), normal(limit)
        print(name, s, j, i, "checked magnitude", abs(v), "limit", limit,
              "really exceeds?", abs(v) > limit)
    return len(hits), sorted({str(x.message) for x in log})


if __name__ == "__main__":
    for integer in (int, np.int64):
        raw = row(integer)
        print(integer.__name__, "numerator", type(raw[0][0].numerator).__name__)
        try:
            count, warnings_seen = inspect(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            print("explicit rejection", type(exc).__name__)
            continue
        print("false positives", count, "warnings", warnings_seen)
        if sys.argv[1:] == ["--fix"] and (count or warnings_seen):
            raise AssertionError("regression in repaired implementation")
        if inspect([[normal(x) for x in raw[0]]])[0]:
            raise AssertionError("native-integer control failed")
