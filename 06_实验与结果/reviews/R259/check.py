"""R259. Positive-depth square checks with exact rational comparisons only."""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import isqrt

Row = tuple[Q, Q, Q, Q]
Box = tuple[Row, Row]
REPORT = Counter()
PAIRS = ((0, 3), (1, 2))
EPS = Q(1, 10**35)


def plane(d: Row) -> bool:
    return min(d) > 0 and 1 / d[0] + 1 / d[3] == 1 / d[1] + 1 / d[2]


def endpoints(b: Row, rows: tuple[Row, ...]) -> Box:
    assert plane(b) and all(plane(d) for d in rows)
    return tuple(map(min, zip(*rows))), tuple(map(max, zip(*rows)))


def inverse_depths(q: Row) -> Row:
    return tuple(1 / x for x in q)


def root_bound(delta: Q, tau: Q, outer: bool) -> Q:
    # A conservative inner interval needs no square roots. For exclusion only,
    # round sqrt(delta**2 + tau**2) outwards using an integer certificate.
    if not outer:
        return max(abs(delta), tau)
    x = delta * delta + tau * tau
    n, d = x.numerator << 512, x.denominator
    a = isqrt(n // d)
    assert a * a * d <= n < (a + 1) ** 2 * d
    return Q(a if a * a * d == n else a + 1, 1 << 256)


def test_box(b: Row, box: Box, tau: Q, radius: Q, *, outer=False,
             window=None, shared=True) -> bool:
    """Inner success gives a checked action. Outer failure excludes any action."""
    low, high = box
    qmin, qmax = [], []
    for old, l, h in zip(b, low, high):
        lo = max(h - radius, h - root_bound(old - h, tau, outer))
        hi = min(l + radius, l + root_bound(old - l, tau, outer))
        if window is not None:
            lo, hi = max(lo, window[0]), min(hi, window[1])
        if lo > hi or hi <= 0:
            return False
        qmin.append(1 / hi)
        qmax.append(1 / lo if lo > 0 else None)
    q = qmin.copy()
    if shared:
        total = max(q[i] + q[j] for i, j in PAIRS)
        for i, j in PAIRS:
            need = total - q[j]
            q[i] = need if qmax[i] is None else min(need, qmax[i])
            q[j] = total - q[i]
            if qmax[j] is not None and q[j] > qmax[j]:
                return False
    if not outer:
        a = inverse_depths(q)
        assert not shared or plane(a)
        for old, x, l, h in zip(b, a, low, high):
            assert x > 0 and (window is None or window[0] <= x <= window[1])
            for z in (l, h):
                assert abs(x - z) <= radius
                assert (x - z) ** 2 <= (old - z) ** 2 + tau ** 2
        if shared:
            REPORT["shared_witnesses"] += 1
            REPORT["unbounded_inverse_boxes"] += int(None in qmax)
    return True


def bracket(b: Row, box: Box, tau: Q, value: Q, *, shared=True, window=None):
    assert test_box(b, box, tau, value, shared=shared, window=window)
    assert not test_box(b, box, tau, value * (1 - EPS), outer=True,
                        shared=shared, window=window)
    REPORT["outward_exclusions"] += 1


def verify_upper(b: Row, box: Box, theta: Q, r: Q):
    tau = theta * r
    bracket(b, box, tau, r, shared=False)
    k = max(*b, *box[1]) / min(*b, *box[0])
    factor = 3 + 68 * (1 - theta) * k**2 if theta < 1 else max(2, 4 - theta)
    assert test_box(b, box, tau, r * factor)
    REPORT["square_upper_tests"] += 1


def four_worlds(t: Q):
    f = 1 + 4 * t**2
    b = inverse_depths((Q(1), Q(1), 2 * t, 2 * t))
    rows = []
    for w in (t, t + t**4):
        h = 2 * t - w
        rows += [inverse_depths((1 + h, Q(1), 2 * t, w)),
                 inverse_depths((Q(1), 1 - h / f, 2 * t - 4 * t**2 * h / f, w))]
    box = endpoints(b, tuple(rows))
    assert all(l < h for l, h in zip(*box))
    assert max(*b, *box[1]) / min(*b, *box[0]) == (1 + t) / t
    return b, box


def four_tests():
    for n in (5, 8, 12, 20, 50, 100, 10**3, 10**6, 10**12):
        t = Q(1, n)
        b, box = four_worlds(t)
        for theta in (Q(0), Q(1, 2), Q(3, 4), Q(99, 100), 1 - 4 * t,
                      1 - t, 1 - t**2, 1 - t**3, Q(1), 1 + t**2, Q(2)):
            r = t / ((1 + 4 * t**2 - t) * (1 + min(1, theta)))
            verify_upper(b, box, theta, r)
            if theta >= 1:
                continue
            tau = theta * r
            f = 2 * t / (1 + 2 * t * tau) - 2 * tau / (1 - tau**2)
            if f > t + t**4 and 1 / t - 1 / f > r:
                bracket(b, box, tau, 1 / t - 1 / f)
                REPORT["four_world_large_checked"] += 1
            else:
                REPORT["four_world_outside_sufficient_regime"] += 1
                if test_box(b, box, tau, r):
                    REPORT["four_world_outside_equal_r"] += 1


def two_worlds(a: Q, k: Q, theta: Q):
    x, d = k * a, 1 + theta
    assert k > 1 and x >= a + d
    b = (a + d, a, x, 1 / (1 / x + d / (a * (a + d))))
    box = endpoints(b, ((a, a, x, x), (a + d, a + d, x, x)))
    assert min(*b, *box[0]) == a and max(*b, *box[1]) == x
    return b, box


def two_radius(a: Q, k: Q, theta: Q, clipped: bool) -> Q:
    x = k * a
    g = (1 - theta) / ((a + theta) * (a + 1))
    return max(Q(1), x - 1 / (1 / (x if clipped else x + theta) + g))


def scales():
    for k in map(Q, (4, 8, 16, 32, 100, 10**3, 10**6, 10**12)):
        thetas = (Q(0), Q(1, 2), Q(3, 4), Q(99, 100), 1 - 1 / k,
                  1 - 4 / k**2, 1 - 1 / k**2, 1 - 1 / k**3, Q(1))
        for a, theta in product((k, k**2, k**4), thetas):
            yield k, a, theta


def two_tests():
    for k, a, theta in scales():
        b, box = two_worlds(a, k, theta)
        verify_upper(b, box, theta, Q(1))
        free, clipped = (two_radius(a, k, theta, c) for c in (False, True))
        bracket(b, box, theta, free)
        bracket(b, box, theta, clipped, window=(a, k * a))
        assert free <= clipped
        if a == k:
            assert free >= Q(39, 200) * (1 - theta) * k**2
        REPORT["two_world_pairs"] += 1
        REPORT["window_strict_increase"] += int(free < clipped)


def matched_scale():
    samples = []
    for k in map(Q, (16, 32, 100, 10**3, 10**6, 10**12)):
        theta, t = 1 - 1 / k, 1 / (k - 1)
        b, box = four_worlds(t)
        r = t / ((1 + 4 * t**2 - t) * (1 + theta))
        tau = theta * r
        f = 2 * t / (1 + 2 * t * tau) - 2 * tau / (1 - tau**2)
        assert f < t
        bracket(b, box, tau, r)
        b2, box2 = two_worlds(k**2, k, theta)
        value = two_radius(k**2, k, theta, False)
        bracket(b2, box2, theta, value)
        assert k - 2 < value < k
        samples.append({"kappa": int(k), "theta": str(theta),
                        "four_R_over_r": "1", "two_R_over_r": str(value)})
    return samples


def all_vary():
    for k, a, theta in scales():
        d, x = 1 + theta, k * a
        b = (a + d, a, x - d, 1 / (1 / (x - d) + d / (a * (a + d))))
        box = endpoints(b, ((a, a, x - d, x - d), (a + d, a + d, x, x)))
        assert all(h - l == d for l, h in zip(*box))
        assert min(*b, *box[0]) == a and max(*b, *box[1]) == x
        verify_upper(b, box, theta, Q(1))
        denominator = (a + theta) * (a + 1) + (x - 1) * (1 - theta)
        val = 1 + (x - 1)**2 * (1 - theta) / denominator
        bracket(b, box, theta, val, window=(a, x))
        bracket(b, box, theta, val)
        assert 1 <= val <= 1 + k**2 * (1 - theta)
        REPORT["two_world_all_vary"] += 1


def rescale(d: Row, factor: Q) -> Row:
    return tuple(z * factor for z in d)


def split(p: Q, q: Q, factor=Q(1)) -> Row:
    # The two diagonals have equal inverse-depth sum, independently split.
    return rescale(inverse_depths((p, q, 1 - q, 1 - p)), factor)


def other_planes():
    cuts = [Q(1, 10**6), Q(1, 10), Q(2, 5), Q(1, 2), Q(3, 4), Q(999, 1000)]
    for i, (p, q) in enumerate(product(cuts, repeat=2)):
        alt = split(cuts[(i + 1) % 6], cuts[(i + 4) % 6])
        seed = split(p, q)
        for dilation in (Q(1) + Q(1, 10**20), Q(7, 4), Q(10**15)):
            rows = (seed, rescale(seed, dilation))
            if i % 3 == 0:
                rows += (split(1 - q, p),)
            lo, hi = endpoints(alt, rows)
            diam, at = max((h - l, j) for j, (l, h) in enumerate(zip(lo, hi)))
            # Pin one baseline coordinate at an extremum of maximum diameter.
            pinned = rescale(alt, (lo if i % 2 else hi)[at] / alt[at])
            for theta in (Q(0), Q(3, 5), 1 - Q(1, 10**30)):
                verify_upper(pinned, (lo, hi), theta, diam / (1 + theta))
            for factor in (Q(1, 10**25), Q(1), Q(10**25)):
                old = rescale(alt, factor)
                for theta in (Q(1), 1 + Q(1, 10**25), Q(3, 2),
                              2 - Q(1, 10**25), Q(2), Q(7)):
                    verify_upper(old, (lo, hi), theta, diam / 2)
                # At zero budget independent optimality follows from interval
                # distance to the baseline and the half-diameter lower bound.
                r = max(diam / 2,
                        max((h - l) - min(abs(b - l), abs(b - h))
                            for b, l, h in zip(old, lo, hi)))
                bracket(old, (lo, hi), Q(0), r, shared=False)
                m, M = min(lo), max(hi)
                j = max(max(z) / min(z) for z in (old, *rows))
                assert M <= j * m + 2 * r
                cap = j * min(M, 6 * r * (M / m)**2)
                assert cap <= 6 * j * (j + 1)**2 * r
                assert test_box(old, (lo, hi), Q(0), cap)
                REPORT["plane_scale_below" if 2 * r < m else "plane_scale_above"] += 1
                REPORT["auxiliary_constant"] += int(min(old) > M)


def scaled_tests():
    k, theta = Q(4), Q(1, 2)
    b, box = two_worlds(k, k, theta)
    free, clipped = [two_radius(k, k, theta, c) for c in (False, True)]
    for factor in (Q(1, 10**25), Q(1), Q(10**25)):
        old, bounds = rescale(b, factor), tuple(rescale(row, factor) for row in box)
        bracket(old, bounds, theta * factor, free * factor)
        bracket(old, bounds, theta * factor, clipped * factor,
                   window=(k * factor, k**2 * factor))
    return {"kappa": str(k), "theta": str(theta), "R_free": str(free),
            "R_with_window": str(clipped)}


def sharp_at_one():
    for n in (3, 4, 10, 100, 10**4, 10**12, 10**25):
        w = Q(1, n)
        b = inverse_depths((Q(1), 1 - w, 1 - w, 1 - 2 * w))
        rows = ((Q(1),) * 4, (1 - w, 1 - w, Q(1), Q(1)),
                (1 - w, Q(1), 1 - w, Q(1)), (1 - w, Q(1), Q(1), 1 + w))
        box = endpoints(b, tuple(map(inverse_depths, rows)))
        r = w / (2 * (1 - w))
        verify_upper(b, box, Q(1), r)
        bracket(b, box, r, r * (1 + 2 * (1 - w) / (1 + w)))
        REPORT["sharp_at_one"] += 1


def zero_limit():
    # True planes have constant depth in (0,u]. Zero is only a limiting
    # endpoint of the depth loss. It is never used to form a true plane.
    for u, theta in product((Q(1, 10**16), Q(1), Q(10**16)),
                            (Q(0), Q(1), Q(3, 2), Q(2))):
        box = ((Q(0),) * 4, (u,) * 4)
        bracket((2 * u,) * 4, box, theta * u / 2, u / 2)
        REPORT["open_world_limit"] += 1


def missing_plane():
    for n in (4, 5, 10, 10**3, 10**10, 10**25):
        t = Q(1, n)
        c = 1 / (2 - t)
        b = (c, Q(1), Q(1), 1 / t)
        box = endpoints(b, ((c,) * 4, (Q(1),) * 4))
        bracket(b, box, Q(0), 1 - c, shared=False)
        bracket(b, box, Q(0), (1 - c) * 2 / t)
        h = (1 - t) / 2
        b = (Q(1),) * 4
        triples = ((Q(0), h, h), (h, Q(0), h), (h, h, Q(0)))
        rows = tuple(inverse_depths((1 + p, 1 - q, 1 - s, t)) for p, q, s in triples)
        box = endpoints(b, rows)
        r = (1 - t) / (1 + t)
        bracket(b, box, Q(0), r, shared=False)
        bracket(b, box, Q(0), r * (1 + t) / t)
        REPORT["missing_plane_pairs"] += 1


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions. Disable Python optimization.")
    four_tests()
    two_tests()
    all_vary()
    other_planes()
    sharp_at_one()
    zero_limit()
    missing_plane()
    results = {"window": scaled_tests(), "matched": matched_scale(), "counts": REPORT}
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
