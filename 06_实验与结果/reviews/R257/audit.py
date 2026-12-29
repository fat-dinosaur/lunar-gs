"""R257: exact checks from the mathematical definitions. No project imports."""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import lcm
from pathlib import Path
import sys


def bounds(rows):
    return tuple((min(c), max(c)) for c in zip(*rows, strict=True))


def depths(row):
    return tuple(Q(1, q) for q in row)


def plane(q):
    return min(q) > 0 and q[0] + q[3] == q[1] + q[2]


def assess(action, start, ranges, tau, *, shared):
    """All worlds are enclosed. Damage is affine in z; error is convex."""
    assert min(action) > 0
    if shared:
        assert plane(depths(action))
    errors = []
    for d, b, pair in zip(action, start, ranges, strict=True):
        for z in pair:
            assert (d - z) ** 2 - (b - z) ** 2 <= tau**2
            errors.append(abs(d - z))
    return max(errors)


def original(t):
    a = 2 - 2 * t
    start = (a, Q(1), Q(1), 2 * t)
    rows = []
    for w in (t, t + t**4):
        for k in range(3):
            p, b, c = (Q(0) if i == k else (2 * t - w) / 2 for i in range(3))
            rows.append((a + p, 1 - b, 1 - c, w))
    return start, rows


def asymmetric(t):
    start = (Q(1), Q(1), 2 * t, 2 * t)
    rows = []
    for w in (t, t + t**4):
        h = 2 * t - w
        db = h / (1 + 4 * t**2)
        rows.extend(((1 + h, Q(1), 2 * t, w), (Q(1), 1 - db, 2 * t - (h - db), w)))
    return start, rows


def check_metric(t, theta, *, new):
    """Recover scalar lower bounds from endpoints and certify equality by actions."""
    base_q, qs = (asymmetric if new else original)(t)
    assert all(map(plane, [base_q, *qs]))
    start = depths(base_q)
    z = bounds([depths(row) for row in qs])
    assert all(l < h for l, h in z)
    for i in range(3):
        assert start[i] in z[i]
    assert start[3] < z[3][0]
    diam = [h - l for l, h in z]
    den = (1 - t + 4 * t**2) if new else (2 - t)
    tau = t * theta / ((1 + min(1, theta)) * den)

    # B is at an initial endpoint. Diameter and protection give independent bounds.
    r = max(max(diam) / 2, diam[1] - tau)
    assert r == t / ((1 + min(1, theta)) * den)
    mid = tuple((l + h) / 2 for l, h in z)
    independent = [max(b - tau, min(b + tau, m)) for b, m in zip(start, mid, strict=True)]
    independent[3] = mid[3]
    assert assess(independent, start, z, tau, shared=False) == r
    assert tau == theta * r

    # Saturate B and C toward the possible truths. Slide A only if the midpoint
    # at Y is reached earlier. Derive the shared radius from the resulting depths.
    step = min(r, tau)
    left = start[0] - step
    b, c = start[1] + step, start[2] + step
    target = 1 / b + 1 / c - 1 / mid[3]
    assert target >= 1 / start[0]
    a = max(left, 1 / target)
    y = 1 / (1 / b + 1 / c - 1 / a)
    shared = (a, b, c, y)
    R = assess(shared, start, z, tau, shared=True)
    assert max(depths(shared)) < 4

    # If R>r, three independent protection endpoints certify the tight lower bound.
    cert = "B"
    if R > r:
        assert start[0] > tau
        qmin = 1 / (start[1] + tau) + 1 / (start[2] + tau) - 1 / (start[0] - tau)
        assert qmin > 0 and R == z[3][1] - 1 / qmin
        cert = "Y"
    else:
        assert R == r

    if new:
        assert cert == "Y" and start[3] <= y < z[3][0]
        kappa = (1 + t) / t
        assert max(h for l, h in z) / min(l for l, h in z) == kappa
        assert diam[:3] == [t / (1 + t), t / den, t / (1 + 2 * t**2)]
        F = 2 * t / (1 + 2 * t * tau) - 2 * tau / (1 - tau**2)
        assert 1 / y == F
    else:
        kappa = 2 / t
        alpha = base_q[0]
        F = (2 * t - 3 * alpha * step) / ((1 + step) * (1 - alpha * step))
        assert F > 0 and R == max(r, 1 / t - 1 / F)
        if theta == 0:
            assert R / r == (2 - t) / (2 * t**2)
        if theta == Q(1, 2):
            assert R == (12 - 11 * t + 2 * t**2) / (9 * (2 - t)) > Q(1, 2)
        if theta >= 1:
            assert R == r
    return cert, r, R, R / (r * kappa**2)


def disparity_grid(n, m, theta):
    """R252's input witnesses only. Columns increase first, then rows."""
    def pixel(i, j):
        x, y, nx, ny = (j, i, m, n) if m == 1 else (i, j, n, m)
        X, Y = Q(x, nx), Q(y, ny)
        if n * m == 1 or theta >= 1:
            s = min(1 + theta, Q(2))
            return tuple(s * u for u in (-1 + 2 * X + 2 * Y, X + Y, -1 + X + 2 * Y, -1 + 2 * X + Y))
        t = Q(1 + ny * x - y)
        G = nx * ny
        first = (t, t + 2 * (t - 1) / G, t - 1 + (t - x) / (G + 1 - nx), t - 1 + X)
        last = (2 * t, 2 * (t + X - Y), 2 * (t - Y), 2 * (t + X - 1))
        return tuple(a + theta * (b - a) for a, b in zip(first, last, strict=True))

    reads = [pixel(i, j) for j in range(m + 1) for i in range(n + 1)]
    K = max(abs(v) for col in reads for v in col)
    return [tuple(Q(1, 2) + v / (4 * (1 + K)) for v in row)
            for row in zip(*reads, strict=True)]


def project(n, m, disp):
    """Triangulate and fit the physical 3D plane from noncollinear corners."""
    f, base = Q(100), Q(1, 400)
    width = n + 1
    points = []
    previous = None
    assert len(disp) == width * (m + 1)
    for k, d in enumerate(disp):
        v, x = divmod(k, width)
        u = x + 1
        assert 0 < d < 1
        Z = f * base / d
        X, Y = Z * u / f, Z * v / f
        points.append((X, Y, Z))
        right = f * (X - base) / Z
        assert right == u - d and f * Y / Z == v and x < right < u
        if x:
            assert previous < right
        previous = right

    def minus(a, b):
        return [x - y for x, y in zip(a, b, strict=True)]

    h = minus(points[n], points[0])
    k = minus(points[-width], points[0])
    normal = [h[i - 2] * k[i - 1] - h[i - 1] * k[i - 2] for i in range(3)]
    assert any(normal)
    for p in points:
        assert sum(a * b for a, b in zip(normal, minus(p, points[0]), strict=True)) == 0


def camera(n, m, worlds):
    """Recover disparity endpoints by searching all integer right-image samples."""
    width = n + 1
    for row in worlds:
        project(n, m, row)
    bands = bounds(worlds)
    smallest = min(h - l for l, h in bands)
    for channels in (2, 1):
        if channels == 1 and smallest == 0:
            continue
        sigma = Q(1, 8 * (n + 2)) if channels == 2 else smallest / (8 * width)
        assert sigma > 0
        for j in range(m + 1):
            row = bands[j * width:(j + 1) * width]
            samples = [Q(1, 4)]
            for l, h in row:
                samples.append(samples[-1] + 2 * sigma / (1 if channels == 2 else h - l))
            assert samples[-1] <= Q(1, 2)

            def rad(pos):
                k = int(pos)
                return samples[k] + (pos - k) * (samples[k + 1] - samples[k])

            def inverse(value):
                k = bisect_right(samples, value) - 1
                assert 0 <= k < width and samples[k] < value < samples[k + 1]
                return k + (value - samples[k]) / (samples[k + 1] - samples[k])

            for u, (l, h) in enumerate(row, start=1):
                low, high = rad(u - h), rad(u - l)
                readings = (low + sigma, high - sigma) if channels == 2 else ((low + high) / 2,)
                assert 0 <= min(readings) <= max(readings) <= 1
                if channels == 2:
                    assert readings[0] > readings[1]  # identical sensor errors would fail
                recovered = u - inverse(min(readings) + sigma), u - inverse(max(readings) - sigma)
                assert recovered == (l, h)
                for d in worlds:
                    signal = rad(u - d[j * width + u - 1])
                    assert all(abs(signal - value) <= sigma for value in readings)
    return 1 if smallest == 0 else 2


def adversarial():
    """Exhaust protection-envelope inequalities on distinct two/three-world boxes."""
    pool = (1, 2, 3, 4, 6, 12)
    scale = lcm(*pool)
    possible = [tuple(scale // q for q in row)
                for row in product(pool, repeat=4) if plane(row)]
    boxes = {bounds(group) for k in (2, 3) for group in combinations(possible, k)}
    ratios = [(1, 1), (1001, 1000), (7, 6), (5, 4), (3, 2), (7, 4), (2, 1)]
    tally = Counter()

    # For theta>=1 the independent radius is half the widest depth interval.
    # Depths are multiplied by 2*den, so all comparisons below use integers.
    for box in boxes:
        diameter = max(h - l for l, h in box)
        assert diameter > 0
        for num, den in ratios:
            tau = diameter * num
            T = diameter * (4 * den - num)
            L = [2 * den * h - tau for l, h in box]
            U = [2 * den * l + tau for l, h in box]
            for y in range(4):
                a, b, c = y ^ 3, y ^ 1, y ^ 2
                tests = ((L[y] - (T - tau), L[a], U[b], U[c]),
                         (L[b], L[c], U[y] + T - tau, U[a]))
                for i, j, k, h in tests:
                    if min(i, j) <= 0:
                        tally["unbounded_positive_endpoint"] += 1
                    else:
                        margin = (i + j) * k * h - (k + h) * i * j
                        assert margin >= 0, (box, num, den, y, tests)
                        tally["strict" if margin else "equality"] += 1
    assert sum(tally.values()) == len(boxes) * len(ratios) * 8
    return {"inverse_grid": pool, "worlds": len(possible), "unique_boxes": len(boxes),
            "theta": [str(Q(*pair)) for pair in ratios], "tested": sum(tally.values()),
            "branches": dict(sorted(tally.items()))}


def run():
    scales = list(map(Q, ("1/1048576", "1/4097", "1/127", "1/29", "1/10", "1/6", "3/14", "999/4000")))
    theta0 = list(map(Q, ("0", "1/19", "1/4", "499999/1000000", "1/2",
                         "500001/1000000", "9/16", "2/3", "23/31", "7/8",
                         "999999/1000000", "1", "1000001/1000000", "7/5", "2", "17")))
    certs, examples, views = Counter(), [], Counter()

    def metric_images(t, *, new):
        base, qs = (asymmetric if new else original)(t)
        project(1, 1, tuple(v / 4 for v in base))
        rows = [tuple(v / 4 for v in row) for row in qs]
        cases = camera(1, 1, rows)
        assert cases == 2
        views["metric" if not new else "new"] += cases
        if t == Q(1, 10) and not new:
            assert camera(1, 1, rows[:3]) == 1
            views["zero_width"] += 1

    for t in scales:
        metric_images(t, new=False)
        for theta in theta0:
            cert, r, R, coeff = check_metric(t, theta, new=False)
            certs[cert] += 1
            if t == Q(1, 10) and theta in {0, Q(1, 2), Q(9, 16), Q(2, 3), 1}:
                examples.append({"theta": str(theta), "independent_radius_m": str(r), "shared_radius_m": str(R),
                                 "ratio": str(R / r), "active_bound": cert})
            if theta == 0 and t == Q(1, 10):
                assert (r, R, R / r) == (Q(1, 19), 5, 95)

    series = []
    for theta in (Q(0), Q(1, 2), Q(2, 3), Q(9, 10), Q(99, 100), Q(999999, 1000000)):
        target = (1 - theta**2) / 2
        gaps = []
        for div in (16, 4096, 1048576):
            t = (1 - theta) / div
            metric_images(t, new=True)
            cert, r, R, coeff = check_metric(t, theta, new=True)
            gaps.append(abs(coeff - target))
        assert gaps[0] > gaps[1] > gaps[2]
        series.append({"theta": str(theta), "last_t": str(t), "last_coefficient": str(coeff),
                       "limit": str(target), "last_relative_diff_below": str(Q(1, 100000))})
        assert gaps[-1] < target / 100000

    sizes = ((1, 1), (1, 2), (2, 1), (1, 7), (7, 1), (2, 2), (3, 4), (8, 5), (11, 7))
    theta1 = list(map(Q, ("0", "1/31", "1/2", "31/32", "1", "4/3", "3/2", "2", "10")))
    for n, m in sizes:
        for theta in theta1:
            cases = camera(n, m, disparity_grid(n, m, theta))
            assert cases == 2
            views["disparity"] += cases
            views["disparity_addresses_per_model"] += (n + 1) * (m + 1)

    return {
        "original": {"t": list(map(str, scales)), "theta": list(map(str, theta0)),
                     "count": sum(certs.values()), "active_bounds": dict(certs),
                     "examples_t_1_10": examples},
        "camera": {"grid_N_M": sizes, "grid_theta": list(map(str, theta1)), "counts": dict(views)},
        "asymmetric": {"t": "(1-theta)/k", "k": [16, 4096, 1048576], "cases": 3 * len(series),
                       "approach": series},
        "upper_bound": adversarial(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This check needs assertions. Disable Python optimization.")
    result = json.dumps(run(), ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--verify"]:
        assert result == Path(__file__).with_name("evidence.json").read_text(encoding="utf-8")
        print("R257 exact checks passed; evidence.json matched.")
    elif not sys.argv[1:]:
        print(result, end="")
    else:
        raise SystemExit("Usage: audit.py [--verify]")
