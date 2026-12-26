"""Decide with explicit model coverage and attained-witness assumptions."""
from fractions import Fraction

from closure import integer


def exact(v):
    return v if isinstance(v, Fraction) else Fraction(integer(v))


def certify(result, denominator, tolerance, *, estimate=None, radius=0,
            model_covered=False, witnesses_valid=False):
    """Report in height units. 'radius' is a certified additive outer error bound.

    With estimate=None, consider the best single scalar, not a feasible map.
    A witness must be physically attainable (including any omitted constraints)
    before it can prove a lower bound. Defaults never claim empirical validation.
    """
    d = integer(denominator)
    r, tau = exact(radius), exact(tolerance)
    if d <= 0 or min(r, tau) < 0:
        raise ValueError("invalid denominator or error budget")
    lo, hi = Fraction(result.lower, d)-r, Fraction(result.upper, d)+r
    l, u = Fraction(result.low.value, d), Fraction(result.high.value, d)
    x = (lo+hi)/2 if estimate is None else exact(estimate)
    upper = max(abs(x-lo), abs(x-hi))
    lower = (u-l)/2 if estimate is None else max(abs(x-l), abs(x-u))
    state = "undecided"
    if model_covered and upper <= tau:
        state = "certified_within_model"
    elif witnesses_valid and lower > tau:
        state = "impossible_at_tolerance"
    elif not model_covered:
        state = "reject_missing_coverage"
    if model_covered and lo > 0:
        direction = "positive"
    elif model_covered and hi < 0:
        direction = "negative"
    else:
        direction = "undecided"
    return dict(status=state, sign=direction, interval=(lo, hi), candidate=x,
                outer_error=upper, witness_error=lower if witnesses_valid else None)
