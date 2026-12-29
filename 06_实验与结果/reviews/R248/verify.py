"""R248. Synthetic rectified stereo, coordinates and disparities in pixels."""
from fractions import Fraction as Q
import json
from pathlib import Path
import sys


TOL = 1e-10
L = [Q(i, 16) for i in range(-128, 129)]
R = [Q(i, 16) for i in range(-224, 81)]
PROBES = list(range(-3, 4))


def check(ok):
    if not ok:
        raise AssertionError("R248 construction or numerical check failed")


def close(x, y):
    check(abs(x - y) < TOL)


def number(x):
    return round(float(x), 12)


def supports(d):
    fits = []
    for a, b in [(-6, -5), (5, 6)]:
        slope = d(b) - d(a)
        intercept = d(a) - slope * a
        check(all(d(u) == intercept + slope * u for u in L if a <= u <= b))
        fits.append((intercept, slope))
    return fits


def monotone(d):
    check(min(map(d, L)) > 0)
    v = [u - d(u) for u in L]
    slope = min(16 * (b - a) for a, b in zip(v, v[1:]))
    check(slope > 0)
    return number(slope)


def fold(smooth):
    def d(u):
        ramp = max(u, 0)
        if smooth and abs(u) <= 1:
            t = Q(u + 1, 2)
            ramp = 2 * t**3 - t**4
        return 6 - Q(7, 20) * ramp

    fits = supports(d)
    predictions = [a + 2*b for a, b in fits]
    check(predictions == [6, Q(53, 10)] and d(2) == predictions[1])
    return dict(fits_intercept_slope=[[number(a), number(b)] for a, b in fits],
                at_2_px=list(map(number, predictions)),
                conflict_px=number(abs(predictions[0] - predictions[1])),
                min_d_px=number(min(map(d, L))), min_secant=monotone(d),
                d_at_0_px=number(d(0)))


def radiance(u, plateau):
    s = max(u - 4, 0) + min(u + 4, 0) if plateau else u
    return 0.5 + float(s) / 32


def errors(values):
    if not values:
        return None
    return dict(n=len(values), mae_px=number(sum(values) / len(values)),
                max_px=number(max(values)), above_half=sum(x > Q(1, 2) for x in values))


def scores(d, common, endpoints):
    a, b = endpoints
    out = {}
    for rule, pred in [("near", lambda u: 6),
                       ("line", lambda u: a + (b - a)*Q(u + 4, 8))]:
        e = {u: abs(pred(u) - d(u)) for u in PROBES}
        out[rule] = {"all": errors(list(e.values())),
                     "both": errors([x for u, x in e.items() if common(u)]),
                     "left_only": errors([x for u, x in e.items() if not common(u)])}
    return out


def pair(near_left):
    a, b = (6, 3) if near_left else (3, 6)

    def front(u):
        return (u < 0) == near_left

    def step(u):
        return 6 if front(u) else 3

    def step_right(v):
        # Test the foreground ray first, then the infinite background.
        return v + (6 if front(v + 6) else 3)

    def common(u):
        return step_right(u - step(u)) == u

    def bridge(u):
        if u <= -4:
            return a
        if u >= 4:
            return b
        t = Q(u + 4, 8) if isinstance(u, (Q, int)) else (u + 4) / 8
        return a + (b - a)*t**3*(10 - 15*t + 6*t**2)

    def inverse(v):
        if v <= -4 - a:
            return float(v + a)
        if v >= 4 - b:
            return float(v + b)
        lo, hi = -4., 4.
        for _ in range(60):
            mid = (lo + hi) / 2
            if mid - bridge(mid) < float(v):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    check(supports(step) == supports(bridge) == [(a, 0), (b, 0)])
    check(all(common(u) for u in L if 5 <= abs(u) <= 6))
    for u in L:
        close(inverse(u - bridge(u)), u)
    for v in R:
        x = inverse(v)
        close(x - bridge(x), v)
    only_l = [u for u in L if not common(u)]
    only_r = [v for v in R if step_right(v) - step(step_right(v)) != v]
    check(only_l == ([] if near_left else [u for u in L if -3 <= u < 0]))
    check(only_r == ([v for v in R if -6 <= v < -3] if near_left else []))

    out = dict(support_d_px=[a, b], conflict_px=abs(a-b),
               bridge_min_secant=monotone(bridge),
               step_left_only_count=len(only_l), step_right_only_count=len(only_r),
               step=scores(step, common, (a, b)),
               bridge=scores(bridge, lambda u: True, (a, b)))
    for plateau in (True, False):
        # Each surface, including hidden background, carries B(u).
        # Left image identity follows directly by construction. In addition
        # check photometry after a round trip for every co-visible point.
        left_diff = []
        for u in L:
            left_step = radiance(u, plateau)
            left_bridge = radiance(inverse(u - bridge(u)), plateau)
            left_diff.append(abs(left_step - left_bridge))
            if common(u):
                close(left_step, radiance(step_right(u - step(u)), plateau))
        right_diff = {v: abs(radiance(step_right(v), plateau)
                             - radiance(inverse(v), plateau)) for v in R}
        peak_v = max(R, key=right_diff.get)
        close(max(left_diff), 0)
        close(right_diff[Q(-9, 2)], 0 if plateau else 1.5 / 32)
        if plateau:
            close(right_diff[peak_v], 0)
        else:
            check(right_diff[peak_v] > TOL)
        out["flat_middle" if plateau else "ramp"] = {
            "max_left_abs": number(max(left_diff)),
            "max_right_abs": number(right_diff[peak_v]),
            "first_max_right_v_px": None if plateau else number(peak_v),
            "right_abs_at_minus_4_5": number(right_diff[Q(-9, 2)]),
            "different_right_count": sum(x > TOL for x in right_diff.values())}

    # Strict B makes exact matches equivalent to equality of left labels.
    # For the step these two right coordinates are the only candidates.
    multiplicity = {}
    for u in L:
        matches = [u - k for k in (3, 6) if step_right(u - k) == u]
        expected = (2 if near_left else 0) if -3 <= u < 0 else 1
        check(len(matches) == expected)
        check((u - step(u) in matches) == common(u))
        if u in PROBES:
            multiplicity[int(u)] = len(matches)
    out["step_ramp_match_counts_in_probe_order"] = list(multiplicity.values())

    out["probe_columns"] = ["u_px", "step_d_px", "bridge_d_px", "step_both",
                            "half_gap_px"]
    out["probes"] = [[u, step(u), number(bridge(u)), common(u),
                      number(abs(step(u)-bridge(u))/2)] for u in PROBES]
    return out


def main():
    data = dict(left_n=len(L), right_n=len(R), pitch_px=1/16,
                fold=fold(False), smooth_fold=fold(True),
                near_left=pair(True), near_right=pair(False))
    result = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--write"]:
        Path(__file__).with_name("result.json").write_text(result, encoding="utf-8", newline="\n")
    elif not sys.argv[1:]:
        check(result == Path(__file__).with_name("result.json").read_text(encoding="utf-8"))
        print("R248 verified")
    else:
        raise SystemExit("usage: verify.py [--write]")


if __name__ == "__main__":
    main()
