"""Exact-rational counterexample checks for R271. Standard library, single thread."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import isqrt

unit = 1 << 240
eps = Q(1, 10**32)
stats = Counter()


def root_bounds(v):
    exact = Q(isqrt(v.numerator), isqrt(v.denominator))
    if exact**2 == v:
        return exact, exact
    k = isqrt((v.numerator * unit**2) // v.denominator)
    lo = Q(k, unit)
    return lo, (lo if lo**2 == v else Q(k + 1, unit))


def plane(row):
    a, b, c, y = row
    assert min(row) > 0 and 1 / a + 1 / y == 1 / b + 1 / c


def system(base, bands, tau):
    plane(base)
    rlo = rhi = Q(0)
    arcs = []
    for b, (l, h) in zip(base, bands, strict=True):
        assert 0 < l <= h
        w = h - l
        left = root_bounds((b - l) ** 2 + tau**2)
        right = root_bounds((b - h) ** 2 + tau**2)
        rlo = max(rlo, w / 2, w - min(left[1], right[1]))
        rhi = max(rhi, w / 2, w - min(left[0], right[0]))
        arcs.append((l, h, left, right))
    assert 0 < rlo <= rhi <= rlo + Q(1, unit)
    return rlo, rhi, arcs


def candidate(arcs, t, outward=False):
    # At t, inverse-depth sums of both diagonals must intersect.
    lows, highs = [], []
    for l, h, left, right in arcs:
        a = h - min(t, right[int(outward)])
        b = l + min(t, left[int(outward)])
        if a > b:
            return None
        lows.append(1 / b)
        highs.append(1 / a if a > 0 else None)
    value = max(lows[0] + lows[3], lows[1] + lows[2])
    q = lows.copy()
    for i, j in ((0, 3), (1, 2)):
        target = value - q[j]
        q[i] = target if highs[i] is None else min(highs[i], target)
        q[j] = value - q[i]
        if highs[j] is not None and q[j] > highs[j]:
            return None
    if None in highs and not outward:
        stats["infinite_ends"] += 1
    return tuple(1 / qi for qi in q)


def verify(base, bands, tau, t, action):
    assert action is not None, (base, bands, tau, t)
    plane(action)
    for b, limits, a in zip(base, bands, action, strict=True):
        for z in limits:
            assert abs(a - z) <= t and (a - z)**2 <= (b - z)**2 + tau**2
    stats["witnesses"] += 1


def bound(r, tau, k):
    if r > tau:
        return min(r * (1 + 2 * k**2), 3 * r + (r - tau) * k**2)
    return max(3 * r / 2, 6 * r - 3 * tau)


def varied_worlds():
    # Independently vary 3 positive inverse depths, infer the fourth one.
    qs = [Q(1, 10**8), Q(1, 3), Q(1), Q(4, 3), Q(10**8)]
    rows = []
    for a, b, c in product(qs, repeat=3):
        if a < b + c:
            row = tuple(1 / q for q in (a, b, c, b + c - a))
            plane(row)
            rows.append(row)
    for i, row in enumerate(rows):
        for step in (1, 13, 37):
            worlds = (row, rows[(i + step) % len(rows)], rows[(i * 7 + 1) % len(rows)])
            bands = [(min(p), max(p)) for p in zip(*worlds, strict=True)]
            radius = max(h - l for l, h in bands) / 2
            for base in (row, rows[(i + 21) % len(rows)]):
                k = max(map(max, (*worlds, base))) / min(map(min, (*worlds, base)))
                for factor in (0, Q(1, 3), Q(9, 10), 1, Q(11, 10), Q(3, 2), 2, 10):
                    tau = factor * radius
                    r, _, arcs = system(base, bands, tau)
                    t = bound(r, tau, k)
                    if r != tau:
                        t *= 1 - eps
                    verify(base, bands, tau, t, candidate(arcs, t))
                    stats["varied_worlds"] += 1


def cover(bands):
    # Fix each true endpoint in turn, construct the other three on the plane.
    for i, limits in enumerate(bands):
        for a in limits:
            intervals = bands.copy()
            intervals[i] = (a, a)
            row = candidate([(l, h, (h - l,), (h - l,)) for l, h in intervals],
                            max(h - l for l, h in intervals))
            plane(row)
            assert row[i] == a
            assert all(l <= x <= h for x, (l, h) in zip(row, bands, strict=True))
            stats["world_endpoints"] += 1


def family(a, theta, k=None):
    beta = min(theta, Q(3, 2))
    d = 1 + min(theta, 1)
    p = d / (a * (a + d))
    b = 1 / (1 / (k * a) + p) - d if theta <= 1 else a + 2
    w = min(Q(2), p * b**2 / (1 + p * b))
    j = 1 / (1 / (b + d) - p)
    base = (a, a + d, b + d, j)
    if theta > 1 and k is not None:
        assert theta >= Q(3, 2) and k * a >= b + d
        base = (a * k,) * 4
    bands = [(a, a + d), (a, a + d), (b, b + d), (b - w, b)]
    if k is not None:
        assert min(map(min, [*bands, base])) == a
        assert max(map(max, [*bands, base])) == k * a
    cover(bands)
    r, _, arcs = system(base, bands, theta)
    assert r == 1
    t0 = bound(r, theta, k if k is not None else j / a)
    t1 = 1 / (1 / (a + d - beta) + 1 / (b + d - beta) - 1 / (a + beta)) - b + w
    if theta <= 1:
        assert t1 == 1 + w + (1 - theta) * (b + 1)**2 / (
            (a + theta) * (a + 1) - (1 - theta) * (b + 1))
        verify(base, bands, theta, t1, candidate(arcs, t1))
        stats["fixed_ratio_theta_le_one"] += 1
    else:
        verify(base, bands, theta, t0 - eps, candidate(arcs, t0 - eps))
        stats["theta_gt_one"] += 1
    assert (t1 == t0 if theta == 1 else t1 < t0)
    assert candidate(arcs, t1 - eps, outward=True) is None
    stats["excluded_improvements"] += 1
    return t0 - t1


def cases():
    varied_worlds()
    for k in map(Q, ("1.0001", "1.1", "1.25", "1.4", "1.5", "2", "10", "100")):
        for theta in map(Q, ("0", "0.1", "0.28", "0.5", "0.99", "1", "1.5", "2", "20")):
            gaps = [family(Q(10**n), theta, k) for n in (8, 12, 18)]
            assert 0 <= gaps[2] <= gaps[1] <= gaps[0] and gaps[2] < Q(1, 10**8)
    for theta in map(Q, ("1.000001", "1.01", "1.1", "1.25", "1.4", "1.49", "1.5", "2", "10")):
        gaps = [family(Q(10**n), theta) for n in (2, 4, 12)]
        assert 0 < gaps[2] < gaps[1] < gaps[0] and gaps[2] < Q(1, 10**8)


if __name__ == "__main__":
    cases()
    print(json.dumps(stats, indent=2, sort_keys=True))
