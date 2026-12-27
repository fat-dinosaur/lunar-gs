"""Exact design arithmetic only. No simulator, RNG, sample reader or project imports."""

from __future__ import annotations

import argparse
import csv
import io
import json
from fractions import Fraction as F
from functools import cache
from math import comb
from pathlib import Path

CAL, N, CELLS, RULES = 160, 128, 16, 8
HALF, LEVEL, LIMIT = F(1, 2), F(1, 40), F(1, 20)
MAX_K = 6
HERE = Path(__file__).resolve().parent


def ceil_ratio(a: int, b: int) -> int:
    return -(-a // b)


GAIN = ceil_ratio(N * CELLS, 10)
ABSOLUTE = ceil_ratio(3 * N * CELLS, 4)


def decimal(x: F, digits: int = 12) -> str:
    """Base 10 truncated towards zero. The decisions never use this display."""
    t = 10**digits
    q, r = divmod(abs(x.numerator) * t // x.denominator, t)
    return ("-" if x < 0 else "") + f"{q}.{r:0{digits}d}"


def value(x: F) -> dict:
    return {"fraction": str(x), "trunc12": decimal(x)}


@cache
def survival(n: int, p: F) -> tuple[int, ...]:
    """Numerators for P(X>=k), 0<=k<=n+1. Denominator is p.denominator**n."""
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("binomial domain")
    a, b = p.numerator, p.denominator - p.numerator
    sums = [0] * (n + 2)
    for k in range(n, -1, -1):
        sums[k] = sums[k + 1] + comb(n, k) * a**k * b**(n - k)
    return tuple(sums)


def tail(n: int, p: F, k: int) -> F:
    sums = survival(n, p)
    return F(sums[min(max(0, k), n + 1)], p.denominator**n)


def cdf(n: int, p: F, k: int) -> F:
    return 1 - tail(n, p, k + 1)


def pmf(n: int, p: F, k: int) -> F:
    return tail(n, p, k) - tail(n, p, k + 1)


@cache
def critical(n: int) -> int:
    """First passing win count at the one-sided level. n+1 means impossible."""
    return next(w for w in range(n + 2) if tail(n, HALF, w) <= LEVEL)


def net_limits(n: int, w: int) -> tuple[int, int]:
    if not 0 <= w <= n <= N:
        raise ValueError("require 0 <= wins <= non-ties <= 128")
    return w - CELLS * (n - w), CELLS * w - (n - w)


def needed(n: int, gain: int, loss: int) -> int:
    """Both criteria at fixed magnitudes (+gain, -loss), no flat/solver gates."""
    if not (1 <= gain <= CELLS and 1 <= loss <= CELLS):
        raise ValueError("count magnitudes must lie in 1..16")
    return max(critical(n), ceil_ratio(GAIN + loss * n, gain + loss))


def power_fixed(n: int, pi: F, magnitudes: tuple[int, int] | None = None) -> F:
    w = critical(n) if magnitudes is None else needed(n, *magnitudes)
    return tail(n, pi, w)


def power_random(h: F, pi: F, magnitudes: tuple[int, int] | None = None) -> F:
    """Average over Bin(128,h) non-ties. h, pi are given conditional probabilities."""
    return sum((pmf(N, h, n) * power_fixed(n, pi, magnitudes)
                for n in range(N + 1)), F(0))


def upper_bracket(k: int, scale: int = 10**9) -> tuple[F, F]:
    """Grid bracket on p for which P_p(K<=k)=0.05. k=128 has no interior root."""
    if not 0 <= k < N:
        raise ValueError("no interior root")
    lo, hi = 0, scale
    while hi - lo > 1:
        m = (lo + hi) // 2
        if cdf(N, F(m, scale), k) >= LIMIT:
            lo = m
        else:
            hi = m
    return F(lo, scale), F(hi, scale)


def calibration() -> dict:
    gamma = cdf(CAL, LIMIT, 1)
    marginal = F(2, CAL + 1)
    # At least seven evaluation positions above the SECOND calibration position.
    # With random tie breaking this means <=1 calibration label among the first 8.
    j = MAX_K + 2
    pooled = F(comb(N, j) + CAL * comb(N, j - 1), comb(N + CAL, j))
    lo, hi = upper_bracket(MAX_K)
    return {
        "bad_cal_one_upper": value(gamma),
        "bad_cal_any_upper": value(RULES * gamma),
        "simultaneous_good_lower": value(1 - RULES * gamma),
        "strict_trigger_marginal_upper": value(marginal),
        "expected_K_upper": value(N * marginal),
        "pooled_K_gt_6_upper": value(pooled),
        "pooled_K_le_6_lower": value(1 - pooled),
        "iid_K_cdf_at_p_0.05": {str(k): value(cdf(N, LIMIT, k)) for k in (1, 2, 3, MAX_K)},
        "one_sided_95_upper_if_6_bracket": [value(lo), value(hi)],
        "bad_cal_any_or_false_primary_upper": value(RULES * gamma + LEVEL),
        "independent_eight_or_marginal_no_ties": value(1 - (1 - marginal)**RULES),
    }


def examples() -> dict:
    """Probability laws for abstract hit counts only, never runs of the forward model."""
    laws = {}
    for name, p, win, loss in (
        ("negative_mean", F(11, 16), (16, 9), (0, 16)),
        ("below_ten_pp", F(83, 128), (16, 13), (15, 16)),
    ):
        a, b = win[0] - win[1], loss[1] - loss[0]
        w = needed(N, a, b)
        laws[name] = {
            "win_pair": win, "loss_pair": loss, "pi": value(p),
            "population_gain": value((p * a - (1 - p) * b) / CELLS),
            "population_native": value((p * win[0] + (1 - p) * loss[0]) / CELLS),
            "minimum_wins": w,
            "probability_pass": value(power_fixed(N, p, (a, b))),
        }
    rate = F(3, 256)
    good = cdf(CAL, rate, 1)
    # Given K=k, only the other N-k may win. Unconditional on K the win rate is 1/2.
    guard = cdf(N, LIMIT, MAX_K)
    joint = sum(pmf(N, LIMIT, k) * tail(N - k, HALF / (1 - LIMIT), critical(N))
                for k in range(MAX_K + 1))
    laws["shared_calibration"] = {
        "flat_rate_low_threshold": value(rate),
        "unconditional_win_probability": value(good),
        "probability_pass": value(good * cdf(N, rate, MAX_K)),
    }
    laws["conditioning_on_eval_guard"] = {
        "probability_sign_pass": value(power_fixed(N, HALF)),
        "probability_both": value(joint),
        "probability_sign_pass_given_guard": value(joint / guard),
    }
    return laws


def sign_rows():
    yield ("n", "ties", "min_w_sign", "p_at_min_exact", "p_before_exact",
           "min_w_both_possible", "min_w_both_forced", "sign_pi_0.6", "sign_pi_0.7")
    for n in range(N + 1):
        w = critical(n)
        maybe, sure = needed(n, CELLS, 1), needed(n, 1, CELLS)
        yield (n, N - n, w if w <= n else "", str(tail(n, HALF, w)) if w <= n else "",
               str(tail(n, HALF, w - 1)), maybe if maybe <= n else "",
               sure if sure <= n else "", decimal(power_fixed(n, F(3, 5))),
               decimal(power_fixed(n, F(7, 10))))


def probability_text(x: F) -> str:
    """Keep tiny nonzero powers visible, while distinguishing exact impossibility."""
    if x == 0:
        return "0"
    e = 0
    while x < F(1, 1000):
        x *= 1000
        e += 3
    return decimal(x) + (f"e-{e}" if e else "")


def power_rows():
    yield ("h", "pi", "sign", "both_abs1", "both_abs2", "both_abs16", "both_possible")
    for h in (F(1), HALF, F(1, 4)):
        for pi in (HALF, F(3, 5), F(7, 10), F(4, 5)):
            yield (str(h), str(pi), *(probability_text(power_random(h, pi, m))
                  for m in (None, (1, 1), (2, 2), (16, 16), (16, 1))))


def csv_text(rows) -> str:
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def reports() -> dict[str, str]:
    summary = {
        "scope": "E030 protocol arithmetic only, no observations",
        "integer_minima": {"net": GAIN, "native_absolute": ABSOLUTE},
        "calibration": calibration(),
        "counterexamples": examples(),
    }
    return {"bounds.json": json.dumps(summary, indent=2, sort_keys=True) + "\n",
            "sign.csv": csv_text(sign_rows()), "power.csv": csv_text(power_rows())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create", action="store_true", help="create all outputs only if absent")
    args = ap.parse_args()
    data = reports()
    if args.create and any((HERE / name).exists() for name in data):
        ap.error("refusing to overwrite an existing report")
    for name, text in data.items():
        path = HERE / name
        if args.create:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        elif path.read_bytes().replace(b"\r\n", b"\n") != text.encode("utf-8"):
            raise SystemExit(f"mismatch in {name}")
        print(name, "created" if args.create else "reproduced (LF)")


if __name__ == "__main__":
    main()
