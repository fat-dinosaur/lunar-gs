"""R269. Deterministic exact checks for the four-ray model, in metres."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import isqrt
from pathlib import Path

ONE = Q(1)
EPS = Q(1, 10**18)
LENGTHS = (81, 243, 729, 2187, 6561)
CRITICAL = Q(4, 3)
MODES = ("fixed_y", "six_wide", "three_wide")


def endpoints(worlds):
    return tuple((min(col), max(col)) for col in zip(*worlds, strict=True))


def root_up(value):
    """Outer dyadic bound using integer square roots, no binary floats."""
    units = 1 << 384
    floor = isqrt(value.numerator * units**2 // value.denominator)
    bound = Q(floor + 1, units)
    assert bound**2 >= value and (bound - Q(1, units))**2 <= value
    return bound


def impossible(worlds, base, tau, trial, relation=None):
    """Intersect constraints world by world. Test both signs, without using F."""
    box = []
    for i, b in enumerate(base):
        limits = []
        for row in worlds:
            z = row[i]
            span = min(trial, root_up((b - z) ** 2 + tau**2))
            limits.append((z - span, z + span))
        lo, hi = max(p[0] for p in limits), min(p[1] for p in limits)
        if lo > hi or hi <= 0:
            return True
        box.append((lo, hi))
    if relation is None:
        return False
    for direction in (1, -1):
        total = Q(0)
        for weight, (lo, hi) in zip(relation, box, strict=True):
            coeff = direction * weight
            if coeff > 0 and lo <= 0:
                break
            total += coeff / (lo if coeff > 0 else hi)
        else:
            if total < 0:
                return True
    return False


def error(worlds, base, tau, action):
    assert min(action) > 0
    maximum = Q(0)
    for row in worlds:
        for z, b, a in zip(row, base, action, strict=True):
            assert (a - z) ** 2 <= (b - z) ** 2 + tau**2
            maximum = max(maximum, abs(a - z))
    return maximum


def geometry(row, relation):
    K, b, c, e = relation
    q = tuple(ONE / z for z in row)
    A, B, C, Y = q
    assert min(q) > 0 and K * A == b * B + c * C + e * Y
    # Calibrated fB = 1/(8K) px m, fixed across each family.
    corners = (Y, B, C, B + C - Y)
    assert 0 < min(corners) <= max(corners) < 8 * K
    assert 1 - (B - Y) / (8 * K**2) > 0


def camera(worlds, bounds, relation):
    K, b, c, _ = relation
    slope = Q(1, 4 * (K + 2))
    sigma = slope / 2
    right = [Q(1, 4) + slope * j for j in range(K + 2)]
    assert 0 < min(right) < max(right) < 1
    # Left samples only at A, B, C and Y, respectively.
    for idx, (x, y) in enumerate(((b, c), (K, 0), (0, K), (0, 0))):
        assert 0 <= y <= K
        u = x + 1
        left_end, right_end = right[u - 1], right[u]
        lo, hi = bounds[idx]
        dmin, dmax = ONE / (8 * K * hi), ONE / (8 * K * lo)
        assert 0 < dmin <= dmax < 1

        def intensity(d):
            return d * left_end + (1 - d) * right_end

        observed = (intensity(dmax) + sigma, intensity(dmin) - sigma)
        assert 0 <= min(observed) <= max(observed) <= 1
        band = [(right_end - v - sigma, right_end - v + sigma) for v in observed]
        low = max(p[0] for p in band) / (right_end - left_end)
        high = min(p[1] for p in band) / (right_end - left_end)
        assert (low, high) == (dmin, dmax)
        for row in worlds:
            measured = intensity(ONE / (8 * K * row[idx]))
            assert all(abs(measured - v) <= sigma for v in observed)
    # Every other admissible plane inside the endpoint box can extend across the window.
    (_, _), (lb, hb), (lc, hc), (ly, hy) = bounds
    assert ONE / hb + ONE / hc > ONE / ly
    assert ONE / lb + ONE / lc - ONE / hy < 8 * K


def cases():
    for theta, L in product((0, Q(2, 7), 1, Q(9, 8), Q(13, 10),
                             CRITICAL - Q(1, 243)), LENGTHS):
        yield ("low", str(theta), L, (4, 1, 1, 2), Q(L), Q(L),
               Q(1, L**2), Q(theta))
    for (beta, gamma), L in product(((1, 2), (2, 1), (1, 3), (2, 5), (3, 4)),
                                     LENGTHS):
        relation = ((beta + gamma) ** 2, beta**2, gamma**2, 2 * beta * gamma)
        yield ("unequal", f"{beta},{gamma}", L, relation,
               Q(beta * L - 1), Q(gamma * L - 1), Q(1, L**3), CRITICAL)
    for family, L in product(("equal", "negative"), LENGTHS):
        offset = Q(1, 2) if family == "equal" else Q(0)
        yield family, str(offset), L, (4, 1, 1, 2), Q(L), L + offset, Q(1, L**4), CRITICAL
    for theta, power in product((Q(11, 8), Q(8, 5), Q(7, 4), Q(39, 20)), (3, 5, 7)):
        K = (2 * theta) // (2 - theta) + 1
        u = Q(4, K - 4)
        yield "high", str(theta), 10**power, (K, 1, 1, K - 2), u, u, Q(1, 10**power), theta


def root_interval(worlds, base, tau, relation):
    """Post-hoc remedy for the finite-scale cases not covered by the asymptotic formula."""
    K, b, c, e = relation
    a, B, C, _ = base
    M = max(w[3] for w in worlds)

    def lower_q(s):
        return (K / (a + s) - b / (B - s) - c / (C - s)) / e

    lo, hi = ONE, tau
    assert lower_q(lo) > ONE / (M - lo)
    assert 0 < lower_q(hi) < ONE / (M - hi)
    for _ in range(160):
        mid = (lo + hi) / 2
        if lower_q(mid) > ONE / (M - mid):
            lo = mid
        else:
            hi = mid
    action = a + hi, B - hi, C - hi, ONE / lower_q(hi)
    geometry(action, relation)
    assert error(worlds, base, tau, action) == hi
    assert impossible(worlds, base, tau, lo, (-K, b, c, e))
    return lo, hi


def evaluate(case, mode):
    family, label, scale, relation, x, y, t, tau = case
    K, b, c, e = relation
    d = 1 + min(ONE, tau)
    Y = t if mode == "fixed_y" else t + t**4

    def true_row(B, C, qY):
        return K / (b / B + c / C + e * qY), B, C, ONE / qY

    def impose(A, B, C):
        return A, B, C, e / (K / A - b / B - c / C)

    worlds = [true_row(x, y, Y), true_row(x + d, y, t), true_row(x, y + d, t)]
    if mode == "six_wide":
        worlds.extend([true_row(x, y, t), true_row(x + d, y, Y), true_row(x, y + d, Y)])
    bounds = endpoints(worlds)
    assert all(lo < hi for lo, hi in bounds[:3])
    assert (bounds[3][0] < bounds[3][1]) == (mode != "fixed_y")
    assert bounds[0][1] - bounds[0][0] < d
    assert max(hi - lo for lo, hi in bounds) == d

    a0 = worlds[0][0]
    base = impose(a0, x + d, y + d)
    m = min(map(min, [base, *worlds]))
    M = max(map(max, [base, *worlds]))
    assert M == ONE / t and m == min(x, y)
    for row in [base, *worlds]:
        geometry(row, relation)
    camera(worlds, bounds, relation)

    shift = min(ONE, tau)
    independent = a0 + shift, x + d - shift, y + d - shift, ONE / Y
    assert error(worlds, base, tau, independent) == 1
    assert impossible(worlds, base, tau, ONE - EPS)
    assert not impossible(worlds, base, tau, ONE)

    if family == "unequal" and label == "1,2":
        depths = [9 / (ONE / row[1] + 8 / row[3]) for row in worlds]
        diff = depths[1] - depths[2]
        assert diff == 18 / ((1 + 8 * t * (scale - 1)) * (1 + 8 * t * (scale + 1)))
        assert diff > 17

    candidate = impose(a0 + tau, x + d - tau, y + d - tau)
    F = ONE / candidate[3]
    if family == "negative":
        assert F < t
        return bounds, base, None, "negative_control", root_interval(worlds, base, tau, relation)
    if F <= Y:
        return bounds, base, F / t, "F_not_above_band", root_interval(worlds, base, tau, relation)
    geometry(candidate, relation)
    R = error(worlds, base, tau, candidate)
    if R != M - candidate[3]:
        return bounds, base, F / t, "near_error_larger", None
    signed = (-K, b, c, e)
    assert not impossible(worlds, base, tau, R, signed)
    assert impossible(worlds, base, tau, R - EPS, signed)
    assert R * t == 1 - t / F
    return bounds, base, F / t, "certified", None


def rounded(q, places=12):
    """Round positive exact ratios to nearest, with halves rounded upward."""
    n = (q * 10**places + Q(1, 2)) // 1
    return f"{n // 10**places}.{n % 10**places:0{places}d}"


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    totals, per_family = Counter(), Counter()
    exceptions, last, roots = [], {}, {}
    for case in cases():
        family, label, scale = case[:3]
        per_family[family] += 1
        result = {mode: evaluate(case, mode) for mode in MODES}
        assert result["six_wide"] == result["three_wide"]
        for mode, (_, _, ratio, status, interval) in result.items():
            totals[status] += 1
            if interval is not None:
                key = f"{family} {label} {scale}"
                lower, upper = interval
                unit = 10**12
                low = lower * unit // 1
                high = upper * unit // 1 + 1
                # Group the three variants using their common outward enclosure.
                prev_low, prev_high = roots.get(key, (low, high))
                roots[key] = (min(low, prev_low), max(high, prev_high))
            if status not in ("certified", "negative_control"):
                exceptions.append([family, label, scale, mode, status])
            if mode == "three_wide" and status == "certified":
                last[f"{family} {label}"] = [scale, rounded(ratio), rounded(1 - 1 / ratio)]
    report = {
        "scope": "exact synthetic axial-depth checks in metres, r=1, no randomness",
        "modes": MODES,
        "design_counts_before_modes": per_family,
        "total_mode_checks": sum(totals.values()),
        "status_by_mode_instance": totals,
        "wide_pairs_with_identical_endpoints_base_and_status": sum(per_family.values()),
        "rejected_radius_decrement_m": str(EPS),
        "outside_asymptotic_certificate": exceptions,
        "post_hoc_radius_enclosures_m_all_three_modes": {
            name: [rounded(Q(x, 10**12)) for x in pair] for name, pair in roots.items()
        },
        "last_certified_three_wide_columns": ["L or 1/t for high", "F/t", "R*t"],
        "last_certified_three_wide_rounded_12_places": last,
    }
    path = Path(__file__).with_name("checks.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(dict(totals), "paired:", sum(per_family.values()), "exceptions:", len(exceptions))


if __name__ == "__main__":
    main()
