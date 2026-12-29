"""Deterministic rational checks for the R246 reviewer constructions.

Run with py312 and -B.  No dependency on the R239 or R244 implementations.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path


def verify_point(lo, hi, action):
    """Interval endpoint checks suffice by convexity (loss) or affinity (excess)."""
    assert lo <= hi
    for truth in (lo, hi):
        assert abs(action - truth) <= 1
        assert (action - truth)**2 <= truth**2
    # Independently certify r >= 1
    # if target width = 2, or if 0 and a unit magnitude value are possible.
    return hi - lo == 2 or (lo <= 0 <= hi and max(-lo, hi) == 1)


def single(weights):
    # Reorient each row to give x0 = sum b[i] x[i], x[i] in [0,1] for i>0.
    b = [F(w, weights[0]) for w in weights[1:]]
    total, largest = sum(b), max(b)
    old = 1 + F(sum(weights) - max(weights), min(weights))
    claimed = min(old, F(sum(weights), min(weights)) - 1)
    # Intersect that hyperplane with the proposed closed truth box.
    low = total - largest
    high = low + min(2, largest)
    lo0, hi0 = max(low, 0), min(high, total)
    assert hi0 == claimed and lo0 >= 1
    lower = verify_point(lo0, hi0, hi0 - 1)
    for coef in b:
        lo = max(0, (low - (total - coef)) / coef)
        hi = min(1, high / coef)
        # Thus every non-target action is forced to zero under strict safety.
        assert lo == 0
        lower |= verify_point(lo, hi, 0)
    assert lower
    # All shared actions are zero. Direct maximum error = hi0.
    assert hi0 >= 1
    return "strictly_tighter" if claimed < old else "same_bound"


def triples(coords):
    # For an affine line on distinct addresses the row relations are triples.
    for left, mid, right in combinations(coords, 3):
        gaps = (right - mid, right - left, mid - left)
        k = F(sum(gaps) - max(gaps), min(gaps))
        if mid - left == min(gaps):
            yield k, left, mid, right
        if right - mid == min(gaps):
            yield k, right, mid, left


def line(coords, m, zero, one, last):
    ts = {x: F(x - zero, one - zero) for x in coords}
    assert m >= 2 and ts[last] == m
    lower = False
    worst_shared = 0
    locks = set()
    for x, t in ts.items():
        assert 1 - m <= t <= 0 or 1 <= t <= m
        values = (t - 1, t, t + (t - 1) / (m - 1))
        lo, hi = min(values), max(values)
        if 0 in values:
            locks.add(x)
        # Intersect the three individual action intervals at radius 1.
        left = max(max(d - abs(d), d - 1) for d in values)
        right = min(min(d + abs(d), d + 1) for d in values)
        assert left <= right
        lower |= verify_point(lo, hi, (left + right) / 2)
        worst_shared = max(worst_shared, -lo, hi)
    assert lower and {zero, one} <= locks
    # Two distinct locks make the shared action identically zero.
    assert worst_shared == m + 1


def audit():
    single_counts = {}
    for size in (3, 4, 5):
        cases = combinations_with_replacement(range(1, 7), size)
        single_counts[str(size)] = dict(Counter(single(w) for w in cases))
    sets = tied = checks = fractional = 0
    for size in range(3, 11):
        for coords in combinations(range(10), size):
            sets += 1
            candidates = list(triples(coords))
            m = max(item[0] for item in candidates)
            extremal = [item for item in candidates if item[0] == m]
            tied += len(extremal) > 1
            fractional += m.denominator > 1
            for triple in extremal:
                line(coords, *triple)
                checks += 1
    return {"single_by_support": single_counts,
            "address_sets": sets, "sets_with_tied_orientations": tied,
            "sets_with_nonintegral_K": fractional,
            "extremal_orientations_checked": checks}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    out = Path(__file__).with_name("checks.json")
    result = json.dumps(audit(), indent=2, sort_keys=True) + "\n"
    if parser.parse_args().write:
        out.write_text(result, encoding="utf-8", newline="\n")
    else:
        assert result == out.read_text(encoding="utf-8")
    print(result, end="")
