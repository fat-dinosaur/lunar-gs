"""Independent LP check of R375. No renderer, images or measured depth needed."""
from fractions import Fraction as F
from math import prod
from pathlib import Path
from random import Random
import json
import sys

from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_算法代码" / "ellipsoid_gs"))
from raybox77 import raybox


def cases():
    rng = Random(37501)
    for n in (1, 2, 4, 8, 16, 32):
        for i in range(48):
            rows = []
            for _ in range(n):
                z = sorted(F(rng.randint(1, 160), 8) for _ in range(2))
                a = sorted(F(rng.randint(0, 16), 16) for _ in range(2))
                rows.append((*z, *a))
            coverage = 1 - prod(1 - (a+b)/2 for _, _, a, b in rows)
            intervals = ((0, 1), (coverage, coverage), (F(1, 4), F(3, 4)), (F(15, 16), 1))
            yield rows, intervals[i % 4]
    yield [(1, 2, 0, 0)], (0, 1)
    yield [(2, 3, 1, 1), (4, 6, F(1, 3), 1)], (1, 1)
    yield [(3, 3, 0, 1)]*4, (F(1, 5), F(1, 5))
    yield [(2, 7, F(2, 5), F(4, 5)), (4, 5, F(1, 4), F(1, 2))], (F(3, 5), F(2, 3))
    yield [(1, 2, 0, 1)], (0, 0)


def lp(rows, window, high):
    low, up = map(F, window)
    if up == 0:
        return None
    n = len(rows)
    sign = -1 if high else 1
    rows = sorted(rows, key=lambda p: p[int(high)])
    objective = [sign*float(p[int(high)]) for p in rows] + [0.]
    constraints = []
    for i, (_, _, a, b) in enumerate(rows):
        for rate, s in ((float(a), -1.), (float(b), 1.)):
            constraints.append([rate*s]*i + [s] + [0.]*(n-i-1) + [-rate*s])
    bound = (float(1/up), float(1/low) if low else None)
    result = linprog(objective, A_ub=constraints, b_ub=[0.]*(2*n),
                     A_eq=[[1.]*n+[0.]], b_eq=[1.],
                     bounds=[(0., 1.)]*n+[bound], method="highs")
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    return sign * result.fun


def verify_hit(hit, rows, window):
    n = len(rows)
    assert len(hit.z) == len(hit.alpha) == n
    for (left, right, a, b), z, alpha in zip(rows, hit.z, hit.alpha, strict=True):
        assert left <= z <= right and a <= alpha <= b
    trans, moment = F(1), F(0)
    for j in sorted(range(n), key=lambda k: hit.z[k]):
        moment += trans * hit.alpha[j] * hit.z[j]
        trans *= (1-hit.alpha[j])
    mass = 1-trans
    assert window[0] <= mass <= window[1] and mass > 0
    assert mass == hit.coverage and moment == mass * hit.D


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    deviations, issues = [], []
    count = feasible = 0
    for trial, (rows, window) in enumerate(cases()):
        count += 1
        bounds = raybox(*zip(*rows), coverage=window)
        flipped = raybox(*zip(*reversed(rows)), coverage=window)
        assert bounds.unanswered == all(a == 0 for _, _, a, _ in rows)
        for high, (hit, alternate) in enumerate(zip(bounds[:2], flipped[:2], strict=True)):
            assert (hit is None) == (alternate is None), trial
            if hit is not None:
                assert hit.D == alternate.D, trial
                verify_hit(hit, rows, window)
                verify_hit(alternate, rows[::-1], window)
                feasible += 1
            lp_val = lp(rows, window, bool(high))
            if (hit is None) != (lp_val is None):
                issues.append([trial, high, "feasibility", lp_val, str(hit)])
            elif hit is not None:
                delta = abs(float(hit.D)-lp_val)
                deviations.append(delta)
                if delta > 1e-7:
                    issues.append([trial, high, "depth", delta, lp_val, str(hit.D)])
    print(json.dumps(dict(boxes=count, feasible_extrema=feasible, lp_checks=count*2,
                          max_abs_m=max(deviations), issues=issues), allow_nan=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
