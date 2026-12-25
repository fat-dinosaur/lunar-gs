"""Scoring-side reference for the selective proposal. No model or file I/O.

Each block has six slots (8P, 8M, 8F, 12P, 12M, 12F). Units are mm.
Eligibility, full spatial support and the common detector are upstream contracts.
Use unrounded measures. Compare paired slots only after sealing all predictions.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import ceil, comb, isfinite
from numbers import Real


PM = (0, 1, 3, 4)
# Both baseline and policy use identical geometric and map limits.
LIMITS = (150, 200, 50)  # absolute depth error, map MAE, absolute map bias
EDGES = ((0, 1, 150), (0, 2, 150), (1, 2, 100))
EXTRA = 25
ALPHA = Fraction(1, 25)  # 0.04 for the single selected primary policy
NULL = (Fraction(1, 10), Fraction(1, 20), Fraction(1, 10))  # W, H, R
CAL_ALPHA = Fraction(1, 100) / 6  # up to three fixed policies, two routes


@dataclass(frozen=True)
class Case:
    route: str  # K keep, G update, R deliberate rejection, X technical failure
    correct: bool | None = None  # fixed detector label agrees with single-world class
    e: Real | None = None
    mae: Real | None = None
    bias: Real | None = None

    def __post_init__(self):
        if self.route not in ("K", "G", "R", "X"):
            raise ValueError("unknown route")
        if not self.sent:
            if any(v is not None for v in (self.correct, self.e, self.mae, self.bias)):
                raise ValueError("rejection or failure cannot carry a measurement")
            return
        if type(self.correct) is not bool:
            raise ValueError("a delivery needs a scored binary decision")
        for v in (self.e, self.mae, self.bias):
            if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v):
                raise ValueError("invalid measurement: score the failed slot as X")
        if self.mae < abs(self.bias):
            raise ValueError("inconsistent map summaries")

    @property
    def sent(self):
        return self.route in ("K", "G")

    @property
    def errors(self):
        if not self.sent:
            raise ValueError("missing slot")
        return abs(self.e), self.mae, abs(self.bias)

    @property
    def bad(self):
        """Absolute individual failure for calibration among delivered cases."""
        if not self.sent:
            raise ValueError("condition on deliveries only")
        return not self.correct or any(x > cap for x, cap in zip(self.errors, LIMITS))


def assess(base, policy):
    """Return W, H, R and diagnostics. R counts all incomplete blocks, including X."""
    if len(base) != 6 or len(policy) != 6:
        raise ValueError("six planned slots are required")
    if any(b.route not in ("K", "X") for b in base):
        raise ValueError("baseline cannot selectively reject or update")
    if any(s.route == "K" and s != b for b, s in zip(base, policy)):
        raise ValueError("K must reproduce the exact baseline delivery")
    risk = set()
    absolute = set()
    for i, (b, s) in enumerate(zip(base, policy)):
        if s.route == "X":
            risk.add(("technical", i))
        if b.correct and not s.correct:
            risk.add(("lost_correct", i))
        if not s.sent:
            continue
        if s.bad:
            absolute.add(("single", i))
        if b.sent and any(y - x > EXTRA for x, y in zip(b.errors, s.errors)):
            risk.add(("regression", i))
    for offset in (0, 3):
        for first, second, cap in EDGES:
            i, j = offset + first, offset + second
            if not (policy[i].sent and policy[j].sent):
                continue
            new = abs(policy[i].e - policy[j].e)
            if new > cap:
                absolute.add(("pair", i, j))
            if base[i].sent and base[j].sent and new - abs(base[i].e - base[j].e) > EXTRA:
                risk.add(("pair_regression", i, j))
    incomplete = not all(s.sent for s in policy)
    qualified = not incomplete and not absolute
    risk.update(absolute)
    credit = 0
    if qualified and not risk and all(b.sent for b in base):
        credit = sum(not base[i].correct for i in PM)
    return dict(U=credit, W=Fraction(credit, 4), H=bool(risk), R=incomplete,
                Y=qualified, reasons=sorted(risk))


def e003_algebra(base, policy):
    """Only E003's error rule on a dense abstract pair, not its original algorithms."""
    if len(base) != 6 or len(policy) != 6:
        raise ValueError("incomplete plan")
    if not all(s.sent for s in (*base, *policy)):
        return False

    def total(row):
        return sum(abs(row[i].e - row[i+1].e) for i in (0, 3))

    added = [sum(abs(policy[i].e) - abs(base[i].e) for i in (w, w+3)) for w in range(3)]
    return total(base) - total(policy) >= 100 and max(added) <= 50


def counts(n, p):
    """Integer binomial mass numerators with a common denominator."""
    if type(n) is not int or n < 1 or not 0 <= p <= 1:
        raise ValueError("invalid binomial law")
    p = Fraction(p)
    a, b = p.numerator, p.denominator
    return [comb(n, k)*a**k*(b-a)**(n-k) for k in range(n+1)], b**n


def threshold(n, p, upper, alpha=ALPHA):
    """First upper or last lower count with one-sided p <= alpha."""
    if not 0 < alpha < 1:
        raise ValueError("invalid size")
    mass, den = counts(n, p)
    order = range(n, -1, -1) if upper else range(n+1)
    total = 0
    for k in order:
        total += mass[k]
        if total > alpha*den:
            return k+1 if upper else k-1
    raise ArithmeticError("invalid threshold")


@lru_cache(maxsize=64)
def excess(n, p):
    """All E[(Bin(n,p)-a)_+] at integer a from 0 through n-1."""
    mass, den = counts(n, p)
    out = [None]*n
    right = total = 0
    for a in range(n-1, -1, -1):
        right += mass[a+1]
        total += right
        out[a] = Fraction(total, den)
    return tuple(out)


def upper_bound(n, p, u):
    """Bound Pr[4 sum_i W_i >= u], independent W_i in [0,1], E W_i <= p."""
    if not 0 <= p <= 1:
        raise ValueError("invalid mean")
    if u <= 0:
        return Fraction(1)
    if u > 4*n:
        return Fraction(0)
    return min(Fraction(1), min(4*e/(u-4*a) for a, e in enumerate(excess(n, p))
                               if 4*a < u))


def cutoffs(n, alpha=ALPHA):
    """Integer counts: min corrected P/M slots, max harms, max incomplete blocks."""
    u_min = ceil(4*min(a+e/alpha for a, e in enumerate(excess(n, NULL[0]))))
    return (min(4*n+1, u_min), threshold(n, NULL[1], False, alpha),
            threshold(n, NULL[2], False, alpha))


def p_joint(n, u, h, r):
    """Conservative intersection-union p value. Count corrected SLOTS in u."""
    if any(type(x) is not int or x < 0 for x in (n, u, h, r)) or u+4*max(h, r) > 4*n:
        raise ValueError("impossible counts")
    values = [upper_bound(n, NULL[0], u)]
    for p, k in zip(NULL[1:], (h, r)):
        mass, den = counts(n, p)
        values.append(Fraction(sum(mass[:k+1]), den))
    return max(values)


def calibrated(m, bad):
    """One route on one iid uniform six-slot draw per calibration block."""
    if type(m) is not int or type(bad) is not int or not 0 <= bad <= m:
        raise ValueError("invalid calibration counts")
    return m > 0 and bad <= threshold(m, Fraction(1, 10), False, CAL_ALPHA)


def choose(ranked, n=384):
    """First eligible recipe by frozen rank. Tuples are (name, mK, badK, mG, badG)."""
    if type(n) is not int or n <= 0 or not 1 <= len(ranked) <= 3:
        raise ValueError("need one to three fixed candidates")
    names = set()
    first = None
    for name, k, bk, g, bg in ranked:
        if not isinstance(name, str) or not name or name in names or k+g > n:
            raise ValueError("invalid recipe or route totals")
        names.add(name)
        valid_k, valid_g = calibrated(k, bk), calibrated(g, bg)
        if valid_k and valid_g and 10*(k+g) >= 9*n and first is None:
            first = name
    return first
