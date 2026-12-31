"""Subdivide nuisance boxes. Outer certificates and separately feasible witnesses."""
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import rho, row_data, direct, peak
from profile80 import circuits, survives, transform, regions, interior


def subdivide(du, bias, depth):
    raw = row_data(F(40), (4, 2, 4), 12)
    zero = F(0)
    count = [0]*(depth+1)
    upper, lower, attained = [], [], []
    known = circuits(transform(raw)) if du else None
    assert interior(transform(raw, (-bias, bias)), (20-du, 20+du),
                    (-20-du, -20+du), 200, 1, 10)

    def record(l, r, t):
        inner = transform(raw, t, inner=True)
        for item in regions(inner, l, r, 200, 1, 10):
            for a in (item.low_block, item.high_block, item.block):
                if a is not None:
                    x, k, y = a
                    for eye, s, i, j in inner:
                        # Ray re-evaluation in a frame shifted to centre midpoint.
                        g = peak(eye, s-(l+r)/2, 0, l-r, a, 200/(l-r))
                        assert i <= g <= j
                    attained.append((k*abs(k)/(x*y), l, r, t, a))

    def visit(l, r, e, a, d):
        L, R, E = (l-e, l+e), (r-e, r+e), (-a[1]+a[0], a[0]+a[1])
        obs = transform(raw, E)
        checks = known if du else circuits(obs)
        if not survives(checks, L, R):
            return
        count[d] += 1
        if d == depth:
            for sect in regions(obs, L, R, 200, 1, 10):
                upper.append(sect.high)
                lower.append(sect.low)
            record(l, r, a[0])
            return
        if du:
            for x in (-e/2, e/2):
                for y in (-e/2, e/2):
                    visit(l+x, r+y, e/2, a, d+1)
        else:
            for t in (-a[1]/2, a[1]/2):
                visit(l, r, e, (a[0]+t, a[1]/2), d+1)
    record(F(20), -F(20), zero)
    visit(F(20), -F(20), du, (zero, bias), 0)
    lo, hi = min(attained)[0], max(attained)[0]
    assert min(lower) <= lo <= hi <= max(upper)
    print("box", du, bias, "survivors by level", count)
    print("outer", rho(min(lower)), rho(max(upper)), "inner witnesses", rho(lo), rho(hi))
    for side in (min, max):
        s, l, r, t, a = side(attained)
        print("attained", float(l), float(r), float(t), *map(float, a))


def fit_audit():
    for d in map(F, (10, 40, 200)):
        ans, replay = [], []
        for b in (8, 10, 12, 16):
            raw = row_data(d, (4, 2, 4), b)
            reg = regions(transform(raw), d/2, -d/2, d*5, 1, 10)
            estimate = direct(raw, d)
            ans.append(any(rho(c.low) <= estimate <= rho(c.high) for c in reg))
            candidate = direct(raw, d, block=True)
            a, k, h = candidate
            assert a > 0 and a*h > k*k
            def matched(obs):
                return sum(lo <= peak(e, s, 0, d, candidate) <= hi for e, s, lo, hi in obs)
            hits = matched(transform(raw, inner=True))
            assert hits == matched(transform(raw))
            replay.append(hits)
        print("fit rho inside", d, ans, "fit replay /12", replay)
    # Duplicate absolute ray coordinate must have overlapping variance intervals.
    sample = ((0, 0, 1, 1), (1, 0, 1, 1))
    assert survives(circuits(sample), 1, -1)
    assert not survives(circuits(sample), 1, -2)
    assert not regions((*sample, (0, 2, 1, 1)), 1, -2, 15, 1, 10)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    fit_audit()
    subdivide(F(1, 20), F(0), 8)
    subdivide(F(0), F(1, 200), 7)
    print("OK")
