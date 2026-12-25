"""R005, before inspection of E003 outcomes.

Pure arithmetic only. No model, terrain code, random draws, seed list, fitted
values or project files are inputs. All example errors are invented integers
in millimetres, in the order P, M, F. E003 v1 parameters at c0e836d.
"""
import argparse
import csv
from fractions import Fraction as Q
from io import StringIO
import json
from math import comb, cos, hypot, radians, sin, sqrt, tan
from statistics import median
from pathlib import Path


N, ALPHA, NULL = 32, Q(1, 20), Q(1, 2)
GAIN, CAP = 50, 25


def tail(n, k, p):
    """P[Bin(n,p) >= k], exactly rational for rational p, including p=0,1."""
    p = Q(p)
    if not 0 <= p <= 1 or not 0 <= k <= n + 1:
        raise ValueError("invalid tail arguments")
    a, b = p.numerator, p.denominator
    return Q(sum(comb(n, j) * a**j * (b-a)**(n-j) for j in range(k, n+1)), b**n)


def critical(n):
    # If no count suffices, return the unattainable n+1.
    num = 0
    for k in range(n, -1, -1):
        num += comb(n, k)
        if num * ALPHA.denominator > ALPHA.numerator * 2**n:
            return k + 1
    raise ArithmeticError("invalid alpha")


def inverse(n, k, level):
    """Bracket the root of tail(n,k,p)=level. Rational bracket width 2^-56 before float conversion."""
    if not 1 <= k <= n or not 0 < level < 1:
        raise ValueError("need an interior root")
    low, high = Q(0), Q(1)
    for _ in range(56):
        mid = (low+high)/2
        if tail(n, k, mid) >= level:
            high = mid
        else:
            low = mid
    return float(high)


def next_design(p, target=Q(4, 5)):
    # Exhaustive scan: exact power is not monotone in n when k jumps.
    for n in range(1, 501):
        k = critical(n)
        if tail(n, k, p) >= target:
            return dict(n=n, k=k, size=float(tail(n, k, NULL)), power=float(tail(n, k, p)))
    return None


def block(*pairs, inclusive=True):
    """A pair is (initial P/M/F errors, refined P/M/F errors) or None on failure."""
    if len(pairs) != 2:
        raise ValueError("a block needs both diameters")
    if any(pair is None for pair in pairs):
        return dict(pass_block=False, reason="incomplete")
    gain = 0
    added = [0, 0, 0]
    for initial, refined in pairs:
        if len(initial) != 3 or len(refined) != 3:
            raise ValueError("three worlds required")
        gain += abs(initial[0]-initial[1]) - abs(refined[0]-refined[1])
        for j in range(3):
            added[j] += abs(refined[j]) - abs(initial[j])
    ok = max(added) <= 2*CAP if inclusive else max(added) < 2*CAP
    return dict(pass_block=bool(gain >= 2*GAIN and ok),
                gain_mm=gain/2, added_mm=[x/2 for x in added])


def responses(errors):
    """Signed errors in the equal-albedo and equal-geometry comparisons, mm."""
    p, m, f = errors
    return dict(geometry=p-f, albedo=m-f)


def examples():
    cancellation = ((-300, 100, 0), (-310, -110, 10))
    stronger = ((-300, 100, -200), (-290, -90, 190))
    good = ((-300, 0, 0), (-100, 0, 0))
    bad = ((-100, 0, 0), (-180, 0, 0))
    same_height = ((-300, -300, 0), (0, 0, 0))
    reversed_sign = ((-1700, 0, 0), (-1600, 0, 0))
    # Same one-world marginals, different joint distributions. Z = +/-1.
    counts = {}
    for mode in ("shared", "independent", "opposite"):
        pairs = []
        for zp in (-1, 1):
            options = dict(shared=(zp,), opposite=(-zp,), independent=(-1, 1))
            for zm in options[mode]:
                pairs.append(((100*zp, -100*zm, 0), (100*zp, 100*zm, 0)))
        n_pass = sum(block(a, b)["pass_block"] for a in pairs for b in pairs)
        counts[mode] = float(Q(n_pass, len(pairs)**2))
    # Abstract rim errors with a constant reference and a perfect floor.
    full = median([0, 300, 300, 0]) - 200
    shared = median([0, 300, 300]) - 200
    return dict(mask_gain_mm=dict(full=full, shared=shared),
                all_worse=block(cancellation, cancellation), cross_size=block(good, bad),
                all_improve_except_geometry=dict(
                    decision=block(stronger, stronger), signed_mm=list(map(responses, stronger))),
                hidden_gain=block(same_height, same_height),
                direction=block(reversed_sign, reversed_sign), coupling=counts,
                mean_gain_mm_at_22=(22*60-10*300)/32)


def geometric_bounds():
    # Analytic envelopes only. No terrain realization.
    slope_b = .18 + .12*6/sqrt(5)*(.8**2)
    slope_inner = .22*(1.5/.86*(1+.12*1.6) + .12*.6)
    slope_outer = .22*(1.5/.28*.12*(1+.6*1.48) + .12*.6)
    s = slope_b + max(slope_inner, slope_outer)
    a, e = radians(16), radians(52)
    denom = (sin(e)-slope_b*cos(e))/hypot(1, slope_b)
    smooth = lambda x: x*x*(3-2*x)
    radius_edge, radius_floor = .86/1.1, .25*1.1
    wall_min = smooth((radius_edge-.14)/.86)
    wall_max = smooth((radius_floor-.03)/.97)
    gain_min = wall_min - wall_max*(1+.12*(1+.6*radius_floor))
    gain_max = 1+.12*(1+.6*1.21)
    # Angular projections of hypothetical height changes. No images or surfaces.
    pitch, shift = .5, .35
    parallax_px = {
        str(angle): [2*h*sin(radians(angle))/pitch for h in (8*.065, 12*.10)]
        for angle in (16, 4)
    }
    return dict(base=slope_b, inner=slope_inner, outer=slope_outer,
                center_parallax_magnitude_px=parallax_px,
                unmodeled_positive_ray_shift_m=dict(
                    dz=shift*pitch/(2*sin(a)), dx=-shift*pitch/(2*cos(a))),
                combined=s, sun_tan=tan(e), projection_derivative_min=cos(a)-s*sin(a),
                max_mimic=.44/denom, wall_min_rim=wall_min, wall_max_floor=wall_max,
                true_contrast_over_drop_min=gain_min,
                contrast_min_m={str(d): d*.065*gain_min for d in (8, 12)},
                contrast_max_m={str(d): d*.10*gain_max for d in (8, 12)})


def table(rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(rows)
    return stream.getvalue()


def reports():
    k = critical(N)
    null_rows = [("hypothetical_K", "tail_numerator_over_2pow32", "tail_p0", "reject")]
    for j in range(N+1):
        num = sum(comb(N, i) for i in range(j, N+1))
        null_rows.append((j, num, format(num / 2**N, ".15g"), int(j >= k)))
    power = [("assumed_block_probability", "pass_probability", "nonpass_probability")]
    for p in sorted({Q(i, 100) for i in range(101)} | {Q(2, 3), Q(9, 10)**5}):
        chance = tail(N, k, p)
        power.append(tuple(format(float(x), ".15g") for x in (p, chance, 1-chance)))
    summary = dict(
        status="design calculations only",
        n=N, critical=k, size=float(tail(N, k, NULL)),
        power_roots={str(p): inverse(N, k, Q(p, 100)) for p in (50, 80, 90, 95)},
        boundary_intervals={
            str(j): dict(one_sided_95_lower=inverse(N, j, ALPHA),
                         two_sided_95_lower=inverse(N, j, ALPHA/2),
                         two_sided_95_upper=inverse(N, j+1, 1-ALPHA/2))
            for j in (21, 22)},
        min_n_at_80_percent={str(i): next_design(Q(i, 100)) for i in (60, 65, 70, 75, 80)},
        repeated_bits_size={str(r): float(tail(N//r, (k+r-1)//r, NULL))
                            for r in (1, 2, 4, 8, 16, 32)},
        examples=examples(), geometry=geometric_bounds(),
    )
    return {"power.csv": table(power), "critical.csv": table(null_rows),
            "design.json": json.dumps(summary, indent=2, allow_nan=False)+"\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = reports()
    directory = Path(__file__).resolve().parent
    for name, value in outputs.items():
        if args.write:
            (directory/name).write_text(value, encoding="utf8", newline="\n")
        if args.check and (directory/name).read_text(encoding="utf8") != value:
            raise ValueError(f"reference table mismatch: {name}")
    print(outputs["design.json"])
