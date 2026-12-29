"""R277. Independent rational checks of the four-point problem and extension."""

from collections import Counter
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json

THETA = Q(4, 3)
SCALES = (16, 64, 256, 4096, 2**20, 2**60)
GAP = Q(1, 2**128)


def root_bound(x, outward):
    """Directed rational enclosure of a nonnegative square root."""
    den = 2**768
    a, b = x.numerator, x.denominator
    sa, sb = isqrt(a), isqrt(b)
    if sa * sa == a and sb * sb == b:
        return Q(sa, sb)
    k = isqrt(a * den * den // b)
    if outward:
        k += 1
    return Q(k, den)


def positive_root_floor(x, power, places=12):
    """Lower endpoint of a width 10^-places display interval, using integers."""
    step = 10**places
    y = x * step**power
    a, b = 0, 1
    while b**power <= y:
        b *= 2
    while b - a > 1:
        mid = (a + b) // 2
        if mid**power <= y:
            a = mid
        else:
            b = mid
    return f"{a // step}.{a % step:0{places}}"


def span(column):
    return max(column) - min(column)


def midpoint(rows):
    return tuple((max(col) + min(col)) / 2 for col in zip(*rows, strict=True))


def residual(depth, weights):
    return sum(w / z for w, z in zip(weights, depth, strict=True))


def check_action(action, rows, old, tau, radius):
    assert min(action) > 0
    for row in rows:
        for a, z, b in zip(action, row, old, strict=True):
            assert abs(a - z) <= radius
            assert (a - z) ** 2 <= (b - z) ** 2 + tau**2


def projection(rows, old, tau, radius, weights, outward, flip=False):
    """Support of the inverse-depth box. None denotes an infinite upper end."""
    value = Q(0)
    for col, b, w in zip(zip(*rows, strict=True), old, weights, strict=True):
        mag = [root_bound((z - b) ** 2 + tau**2, outward) for z in col]
        lo = max(z - min(radius, r) for z, r in zip(col, mag, strict=True))
        hi = min(z + min(radius, r) for z, r in zip(col, mag, strict=True))
        if not outward:
            mid = (min(col) + max(col)) / 2
            assert lo <= mid <= hi
        if flip:
            # Deliberate error: take the protection radius from the opposite end.
            lo = max(col) - min(radius, mag[col.index(min(col))])
            hi = min(col) + min(radius, mag[col.index(max(col))])
        if w > 0 and lo <= 0:
            return None
        value += w / (lo if w > 0 else hi)
    return value


def passes_both(rows, old, radius, weights):
    for direction in (-1, 1):
        lam = tuple(w * direction for w in weights)
        upper = projection(rows, old, THETA, radius, lam, False)
        if upper is not None and upper < 0:
            return False
    return True


def world_data(beta, gamma, x, y, t, width, cross, size):
    """Order A, B, C, Y. All inputs and the returned lengths are rational."""
    k = (beta + gamma) ** 2
    b, g, e = beta**2, gamma**2, 2 * beta * gamma
    weights = (-k, b, g, e)

    def row(qb, qc, qy):
        return (k / (b * qb + g * qc + e * qy), 1 / qb, 1 / qc, 1 / qy)

    rows = (
        row(1 / x, 1 / y, t + width),
        row(1 / (x + 2), 1 / y - cross / (g * size**3), t),
        row(1 / x - cross / (b * size**3), 1 / (y + 2), t),
    )
    old = (rows[0][0], x + 2, y + 2, e / (k / rows[0][0] - b / (x + 2) - g / (y + 2)))
    for line in (*rows, old):
        assert min(line) > 0 and residual(line, weights) == 0
    assert old[0] == min(r[0] for r in rows)
    assert min(r[1] for r in rows) == x and max(r[1] for r in rows) == x + 2
    assert min(r[2] for r in rows) == y and max(r[2] for r in rows) == y + 2
    assert max(r[3] for r in rows) == 1 / t and min(r[3] for r in rows) == 1 / (t + width)
    return rows, old, weights


def force(old, lam):
    # Each old near depth occurs in a true world. Reach three protection walls.
    near = tuple(b + (THETA if w < 0 else -THETA) for b, w in zip(old[:3], lam[:3], strict=True))
    return near, -residual(near, lam[:3]) / lam[-1]


def check_lower(rows, old, lam, near, forced, t, scale=Q(1)):
    action = (*near, 1 / forced)
    radius = 1 / t - 1 / forced
    assert radius > THETA and residual(action, lam) == 0
    scaled = tuple(tuple(z * scale for z in row) for row in rows)
    start = tuple(z * scale for z in old)
    answer = tuple(z * scale for z in action)
    check_action(answer, scaled, start, THETA * scale, radius * scale)
    assert residual(answer, lam) == 0
    smaller = (radius - GAP) * scale
    upper = projection(scaled, start, THETA * scale, smaller, lam, True)
    assert upper is not None and upper < 0
    flipped = projection(scaled, start, THETA * scale, smaller, lam, True, flip=True)
    return flipped is None or flipped >= 0


def cases():
    for s in (Q(0), Q(1, 2), Q(1), Q(3, 2)):
        yield f"offset_{s}", 1, 1, -1, s - 1, 4
    yield "original_equal", 1, 1, 0, Q(1, 2), 4
    yield "original_unequal", 1, 2, -1, -1, 3
    yield "unequal_1_3", 1, 3, -1, -1, 3
    yield "unequal_2_3", 2, 3, -1, -1, 3
    yield "shift_t_equal", 1, 1, 0, Q(1, 2), 3
    yield "shift_t_unequal", 1, 2, -1, -1, 2


def audit():
    counts, pair_counts, flips = Counter(), Counter(), Counter()
    details, limits = [], {}
    scaled_trials = 0
    for name, b, g, dx, dy, power in cases():
        beta, gamma = Q(b), Q(g)
        for positive in (False, True):
            for size in SCALES:
                t = Q(1, size**power)
                x, y = beta * size + dx, gamma * size + dy
                pad = t**4 if positive else Q(0)
                rows, old, lam = world_data(beta, gamma, x, y, t, pad, Q(0), size)
                widths = [span(col) for col in zip(*rows, strict=True)]
                assert widths[1:3] == [2, 2] and bool(widths[3]) == positive
                near, forced = force(old, lam)
                summary = dict(case=name, positive=positive, L=size,
                               sign_F_minus_Ymax=(forced > t + pad) - (forced < t + pad))
                details.append(summary)
                if widths[0] > 2:
                    status = "A_too_wide"
                else:
                    assert max(widths) == 2
                    check_action(midpoint(rows), rows, old, THETA, Q(1))
                    if name.startswith("original_"):
                        for omit in range(3):
                            pair = rows[:omit] + rows[omit+1:]
                            assert max(span(col) for col in zip(*pair, strict=True)) == 2
                            for radius in (2, 3):
                                ok = passes_both(pair, old, radius, lam)
                                pair_counts[f"T={radius}, feasible={ok}"] += 1
                    if forced <= t + pad:
                        status = "F_below_or_at_Ymax"
                    elif 1 / t - 1 / forced <= THETA:
                        status = "Y_not_dominant"
                    else:
                        status = "certified"
                        flips[str(check_lower(rows, old, lam, near, forced, t))] += 1
                        if size == max(SCALES) and name.startswith("original_"):
                            for scale in (Q(2**80), Q(1, 2**80)):
                                check_lower(rows, old, lam, near, forced, t, scale)
                                scaled_trials += 1
                        if power == (4 if b == g else 3):
                            all_depths = [d for row in (*rows, old) for d in row]
                            kappa = max(all_depths) / min(all_depths)
                            ratio_power = (1 / t - 1 / forced)**(power-1) / kappa**power
                            summary["ratio_lower"] = positive_root_floor(ratio_power, power-1)
                            if size == max(SCALES):
                                c = (Q((dy-dx)**2, 6) if b == g else
                                     Q(4*(b-g)**2, 9*(b+g)*b*b*g*g))
                                target = (c / (1+c))**(power-1) * min(b, g)**power
                                assert abs(ratio_power - target) < Q(1, 10**12) * target
                                assert limits.get(name, summary["ratio_lower"]) == summary["ratio_lower"]
                                limits[name] = summary["ratio_lower"]
                summary["status"] = status
                counts[status] += 1
    return dict(counts=dict(counts), pair_checks=dict(pair_counts), scale_checks=scaled_trials,
                flipped_loses_strict_certificate=dict(flips), largest_scale_ratios=limits, rows=details)


def witnesses(beta, gamma):
    alpha = beta + gamma
    yield "A", 1 / alpha**2, 1 / alpha**2
    for swap in (False, True):
        left, right = (gamma, beta) if swap else (beta, gamma)
        side = "C" if swap else "B"
        h = (1 / alpha + 1 / left) / 2
        a, d = h**2, (h - left * h**2) / right
        yield f"interior_{side}", *((d, a) if swap else (a, d))
        for factor in (2, 4):
            h = factor / left
            a, d = (h + right * h**2) / alpha, (h - left * h**2) / alpha
            yield f"exterior_{side}_{factor}", *((d, a) if swap else (a, d))
    yield "strict", 2 / alpha**2, 2 / alpha**2
    yield "violator", 1 / (2 * alpha**2), 1 / (2 * alpha**2)


def depth_at_z(row, u, v):
    qz = u / row[1] + v / row[2] + (1 - u - v) / row[3]
    assert qz > 0
    return 1 / qz


def extension():
    results = []
    counts = Counter(passes_width_False=0, retains_lower_False=0)
    max_err = Q(0)
    for b, g in ((1, 1), (1, 2), (1, 3), (2, 3)):
        beta, gamma = Q(b), Q(g)
        delta = Q(1, 32) if b == g else Q(0)
        power = 4 if b == g else 3
        for perturbed in (False, True):
            cross = 1 / (beta + gamma) if perturbed else Q(0)
            for size in SCALES:
                t = Q(1, size**power)
                x = beta * size - 1
                y = gamma * (size + delta) - 1
                rows, old, lam = world_data(beta, gamma, x, y, t, t**4, cross, size)
                near, forced = force(old, lam)
                bad = []
                columns, bases = [], []
                for name, a, d in witnesses(beta, gamma):
                    u, v = a * beta**2, d * gamma**2
                    h = beta * a + gamma * d
                    criterion = max(abs(a), abs(d), abs(a-d)) - h**2
                    assert h > 0
                    assert ((name == "violator" and criterion > 0)
                            or (name == "strict" and criterion < 0)
                            or (name not in {"violator", "strict"} and criterion == 0))
                    depths = tuple(depth_at_z(row, u, v) for row in rows)
                    start = depth_at_z(old, u, v)
                    if name == "A":
                        assert depths == tuple(row[0] for row in rows) and start == old[0]
                    wb = d * (cross - 4 * a * (1-gamma*delta) / h) / h**2
                    wc = a * (cross - 4 * d * (1+beta*delta) / h) / h**2
                    if perturbed and criterion == 0:
                        leading = (Q(0), a, d)
                        next_terms = (Q(0), wb, wc)
                        for i, x_i in enumerate(leading):
                            for j, x_j in enumerate(leading):
                                if x_i - x_j == h**2:
                                    assert next_terms[i] < next_terms[j]
                    if size == max(SCALES):
                        for i, (coef, correction) in enumerate(((a, wb), (d, wc)), start=1):
                            approx = size * (depths[i] - depths[0] - 2*coef / h**2)
                            err = abs(approx - correction)
                            max_err = max(max_err, err)
                            assert err < Q(1, 10**10)
                    if name == "violator":
                        assert span(depths) > 2 or size != max(SCALES)
                        counts["violator_fails"] += int(span(depths) > 2)
                        continue
                    if span(depths) > 2:
                        bad.append(name)
                    if name != "A":
                        columns.append(depths)
                        bases.append(start)
                assert len(columns) == 7
                if not bad:
                    counts["passes_width_" + str(perturbed)] += 1
                    enlarged = tuple(row + add for row, add in zip(rows, zip(*columns, strict=True), strict=True))
                    check_action(midpoint(enlarged), enlarged, (*old, *bases), THETA, Q(1))
                lower = forced > t + t**4 and 1/t - 1/forced > THETA
                if lower and not bad:
                    check_lower(rows, old, lam, near, forced, t)
                    counts["retains_lower_" + str(perturbed)] += 1
                if perturbed and size == max(SCALES):
                    assert lower and not bad
                results.append(dict(beta=b, gamma=g, L=size, cross=perturbed,
                                    widths_above_two=bad, Y_dominant=lower))
    return dict(counts=dict(counts), max_first_order_error_at_largest_L_upper=
                str(Q(1 + (max_err * 10**20) // 1, 10**20)), rows=results)


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    report = dict(four=audit(), added=extension())
    out = Path(__file__).with_name("checks.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for key, part in report.items():
        print(key, {k: v for k, v in part.items() if k != "rows"})


if __name__ == "__main__":
    main()
