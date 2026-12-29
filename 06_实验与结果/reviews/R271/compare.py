"""Post-comparison checks. All calculations use exact fractions, no measurements."""

from fractions import Fraction as Q
import json

from audit import bound, candidate, cover, eps, plane, stats, system, verify

summary = {}


def inv(xs):
    return tuple(Q(1) / x for x in xs)


def endpoints(rows):
    for row in rows:
        plane(row)
    return [(min(xs), max(xs)) for xs in zip(*rows, strict=True)]


def camera(base, bands):
    plane(base)
    assert max(inv(base)) < 4
    ds = [(1 / (4 * h), 1 / (4 * l)) for l, h in bands]
    assert all(0 < l < h < 1 for l, h in ds)
    # Left addresses (1,0),(2,0),(1,1),(2,1), right columns 0,1,2.
    for two in (False, True):
        sigma = Q(1, 24) if two else min(h - l for l, h in ds) / 16
        slopes = [Q(1, 12) if two else 2 * sigma / (h - l) for l, h in ds]
        for j in (0, 2):
            right = [Q(1, 4)]
            for slope in slopes[j:j + 2]:
                right.append(right[-1] + slope)
            assert right[-1] <= Q(1, 2)
            for u, (l, h) in enumerate(ds[j:j + 2], start=1):
                y0 = (1 - h) * right[u] + h * right[u - 1]
                y1 = (1 - l) * right[u] + l * right[u - 1]
                obs = [y0 + sigma, y1 - sigma] if two else [(y0 + y1) / 2]
                assert all(0 <= y <= 1 and abs(y - z) <= sigma
                           for y in obs for z in (y0, y1))
                slope = right[u] - right[u - 1]
                recovered = ((right[u] - min(obs) - sigma) / slope,
                             (right[u] - max(obs) + sigma) / slope)
                assert recovered == (l, h)
                stats["camera_bands"] += 1
    stats["camera_scenes"] += 1


def radius(base, bands, theta, r, exact=None):
    tau = theta * r
    lo, hi, arcs = system(base, bands, tau)
    assert lo == hi == r
    if exact is not None:
        verify(base, bands, tau, exact, candidate(arcs, exact))
        assert candidate(arcs, exact - eps * r, outward=True) is None
        stats["two_sided"] += 1
    return arcs


def original(k, theta):
    # R265, m=1. Four true planes are reconstructed before any action check.
    r = min(k - 1, Q(1)) / (32 * k**2)
    w = (1 + theta) * r
    u = 1 + w
    d = 1 - 1 / u
    h = min(2 * r, k - 1 / (1 / k + d))
    c = k - h - w
    e, f = 1 / c - 1 / (k - h), 1 / (k - h) - 1 / k
    base = (u, Q(1), c, 1 / (d + 1 / c))
    assert min(base) >= 1 and max(base) <= k
    rows = [inv((1 / u + a, 1 - b, 1 / c - v, 1 / k + y))
            for a, b, v, y in ((0, d, e, f), (d, 0, e, f), (e, d, 0, f), (f, d, e, 0))]
    bands = endpoints(rows)
    assert bands == [(Q(1), u), (Q(1), u), (c, k - h), (k - h, k)]
    camera(base, bands)
    t = k - 1 / (1 / (k - h - r) + 1 / (u - r) - 1 / (u - theta * r))
    radius(base, bands, theta, r, t)
    if theta == 1:
        assert t == 3 * r
    else:
        assert t < bound(r, theta * r, k)
    if (1 + theta) * k**2 == 2:
        stats["joint_branch"] += 1
    stats["original"] += 1


def transition(t, theta):
    factor = 1 + 4 * t**2
    base = inv((1, 1, 2 * t, 2 * t))
    rows = []
    for y in (t, t + t**4):
        h = 2 * t - y
        rows.append(inv((1 + h, 1, 2 * t, y)))
        rows.append(inv((1, 1 - h / factor, 2 * t - 4 * t**2 * h / factor, y)))
    bands = endpoints(rows)
    camera(base, bands)
    r = t / ((factor - t) * (1 + min(1, theta)))
    step = min(theta, 1) * r
    f = 2 * t / (1 + 2 * t * step) - 2 * step / (1 - step**2)
    exact = max(r, 1 / t - 1 / f)
    radius(base, bands, theta, r, exact)
    stats["transition_flat" if exact == r else "transition_amplified"] += 1
    return exact / r


def box_reduction(base, bands, theta, signs, y):
    # FIXED section 5. Enlarge from each adverse endpoint only.
    m = min(map(min, [base, *bands]))
    big = max(map(max, [base, *bands]))
    z = [limits[0 if s == 1 else 1] for limits, s in zip(bands, signs)]
    other = [min(big, max(m, a + 2 * s)) for a, s in zip(z, signs)]
    gap = sum(s / a for a, s in zip(z, signs))
    widths = [abs(1 / a - 1 / b) for a, b in zip(z, other)]
    assert 0 <= gap <= sum(widths) - max(widths)
    far = [1 / (1 / a - s * min(gap, d)) for a, s, d in zip(z, signs, widths)]
    enlarged = [(min(a, b), max(a, b)) for a, b in zip(z, far)]
    assert all(l <= l0 <= h0 <= h for (l, h), (l0, h0) in zip(enlarged, bands))
    chosen = []
    for i, (b, a, s) in enumerate(zip(base, z, signs)):
        if i != y:
            assert b == a
            chosen.append(s / (a + s * theta))
    action = -signs[y] / sum(chosen)
    t = signs[y] * (action - z[y])
    assert 3 - theta <= t < 6 - 3 * theta
    assert t**2 <= (z[y] - base[y])**2 + theta**2
    radius(base, enlarged, theta, Q(1), t)
    stats["fixed_reduction_left" if signs[y] == 1 else "fixed_reduction_right"] += 1
    return t


def finite(a, theta):
    p = 2 / (a * (a + 2))
    for left in (True, False):
        if left:
            base = (a, a + 2, a + 4, 1 / (1 / (a + 4) - p))
            bands = [(a, a + 2)] * 2 + [(a + 2, a + 4), (a, a + 2)]
            signs = (1, -1, -1, 1)
            t = 1 / (1 / (a + 2 - theta) + 1 / (a + 4 - theta) - 1 / (a + theta)) - a
            k = base[-1] / a
            assert t > 4 - theta - 2 * (theta - 1) * k**2
            if k == 6 and theta == Q(5, 4):
                assert t == Q(1175, 604)
                summary["finite_K6"] = str(t)
        else:
            base = (a + 2, a, a, 1 / (1 / a + p))
            bands = [(a, a + 2)] * 3 + [(a + 2, a + 4)]
            signs = (-1, 1, 1, -1)
            t = a + 4 - 1 / (2 / (a + theta) - 1 / (a + 2 - theta))
        cover(bands)
        camera(base, bands)
        if t >= 3 - theta:
            assert box_reduction(base, bands, theta, signs, 3) == t
        arcs = radius(base, bands, theta, Q(1), t if t >= theta else None)
        verify(base, bands, theta, max(t, theta), candidate(arcs, max(t, theta)))
        stats["fixed_finite"] += 1


def limits(k, theta):
    a = Q(10**15)
    p = 2 / (a * (a + 2))
    c = 1 / (1 / (a * k) + p)
    b0 = 3 - theta
    c0 = 4 - theta - 2 * (theta - 1) * k**2
    for b, target in ((a + 2, b0), (c - 2, c0)):
        if target < max(b0, c0):
            continue
        bands = [(a, a + 2)] * 2 + [(b, b + 2), (b - 2, b)]
        base = (a, a + 2, c, a * k)
        cover(bands)
        camera(base, bands)
        arcs = radius(base, bands, theta, Q(1))
        tol = Q(1, 10**7)
        assert candidate(arcs, target - tol, outward=True) is None
        verify(base, bands, theta, target + tol, candidate(arcs, target + tol))
        stats["asymptotic_B" if b == a + 2 else "asymptotic_C"] += 1


def denominator():
    m, big, tau = Q(100), Q(200), Q(1, 4)
    base = (Q(405, 4), m, Q(16200, 79), big)
    bands = endpoints([(m, m, big, big), (Q(405, 4), Q(405, 4), big, big)])
    t = Q(438899, 159607)
    radius(base, bands, tau, Q(1), t)
    verify(base, bands, tau, t, (Q(101), Q(401, 4), big + t, Q(799, 4)))
    assert 1 <= m**2 / (8 * big) and (big + 1) * (big + t) > big * (big + t)
    summary["denominator"] = str(t)


def window():
    one, m, big = Q(1), Q(4900, 51), Q(100)
    t0, t1, t2, theta = Q(11, 10), Q(13, 10), Q(4, 3), Q(3, 2)
    base = (m, Q(98), Q(98), big)
    low = Q("99.9")
    bands = endpoints([base, (Q(98), Q(98), big, big), (Q(98), big, Q(98), big),
                       (Q(98), Q(98), low, low)])
    camera(base, bands)
    arcs = radius(base, bands, theta, one)
    def aim(t):
        return (m + t, big - t, big - t, 1 / (2 / (big - t) - 1 / (m + t)))
    verify(base, bands, theta, t0, aim(t0))
    assert aim(t0)[-1] > big
    assert 2 / (big - t1) - 1 / (m + t1) < 1 / big
    assert candidate(arcs, t1, outward=True) is not None
    verify(base, bands, theta, t2, aim(t2))
    assert all(m <= z <= big for z in aim(t2))
    summary["window_free_Y"] = str(aim(t0)[-1])
    summary["window_capped_Y"] = str(aim(t2)[-1])


def run():
    for k in map(Q, ("1.0001", "1.1", "1.25", "1.4", "1.5", "2", "10", "100")):
        for theta in map(Q, ("0", "0.1", "0.28", "0.5", "0.99", "1")):
            original(k, theta)
        for theta in map(Q, ("1.000001", "1.01", "1.1", "1.25", "1.4", "1.4999")):
            limits(k, theta)
    for a in map(Q, (3, 4, 6, 10, 20, 80, 500, 10**10)):
        for theta in map(Q, ("1.01", "1.1", "1.25", "1.3", "1.4", "1.4999")):
            finite(a, theta)
    for t in map(Q, ("0.249", "0.2", "0.125", "0.01", "0.0001", "0.000000000001")):
        for theta in map(Q, ("0", "0.25", "0.5", "0.75", "0.99", "1", "1.5", "2")):
            transition(t, theta)
    k = Q(10**12)
    for beta in map(Q, ("-5", "-2.5", "-2", "0", "1", "5")):
        t = transition(1 / (k - 1), 1 - 2 / k - beta / k**2)
        assert abs(t - max(1, Q(7, 2) + beta)) < Q(1, 10**8)
    denominator()
    window()
    print(json.dumps({"checks": stats, "examples": summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    run()
