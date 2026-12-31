"""Post-hoc two-layer example for the controller's independent LP check."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lp_check import lp, raybox


def check(k):
    eps = F(1, 2**k)
    p = 1 - eps / 2
    t = 1 / p
    rows = [(1, 1, 0, 1), (2, 2, 1-eps, 1-eps)]
    # Relative to the independent natural-unit calculation with a1=1/2.
    masses = (F(1, 2), (1-eps)/2)
    assert sum(masses) == p
    exact = (masses[0]+2*masses[1])/p
    assert exact == 1+(1-eps)/(2-eps)
    x1, x2 = F(1), F(0)
    assert x1+x2 == 1 and 0 <= x1 <= t and x2 <= (1-eps)*(t-x1)
    residual = (1-eps)*(t-x1)-x2
    assert residual == eps*(1-eps)/(2-eps) == eps*(exact-1)
    limits = raybox(*zip(*rows), coverage=(p,p))
    assert limits.minimum.D == limits.maximum.D == exact
    observed = [lp(rows, (p, p), direction) for direction in (False, True)]
    return dict(k=k, exact_m=str(exact), residual=str(residual),
                nominal_m=float(exact), near_error_m=float(exact-1),
                highs=observed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    print(json.dumps(dict(scipy=scipy.__version__,
                          examples=[check(k) for k in (10, 20, 24, 28, 32, 40, 50)]),
                     indent=1, allow_nan=False))
