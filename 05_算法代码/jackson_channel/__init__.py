"""E014 sensitivity only. Nothing is fitted, selected, reweighted or written."""
from collections import defaultdict
from fractions import Fraction
from math import inf, lcm, nextafter

from .inputs import CONTRASTS, ORBITS, edges, read
from .optimize import curves, extremum

__all__ = ("channel_summary",)
LIMIT = 4096
TOLERANCE = 20_000  # denominator, target 1/20000 metre per side


def outward(r, sign):
    x = float(r)
    # Nearest binary64 may be on the wrong side of an exact rational endpoint.
    return nextafter(x, sign*inf) if sign*(Fraction(x)-r) < 0 else x


def interval(lo, hi, scale):
    return [outward(Fraction(lo, scale), -1), outward(Fraction(hi, scale), 1)]


def frame_pressure(terms, unit, den, orbits=ORBITS):
    """Release references on at most one frame per orbit, no change in eligibility."""
    cap, scale = 5*unit, unit*den
    totals = defaultdict(int)
    widths = defaultdict(int)
    for e in terms:
        key = (e.orbit, e.record)
        totals[key] += e.weight*(min(abs(e.b), cap)-min(abs(e.a), cap))
        widths[key] += e.weight*min(abs(e.b-e.a), cap)
    gain = sum(totals.values())
    endpoints, policies = [], []
    for sign in (-1, 1):
        changes = dict.fromkeys(orbits, 0)
        selected = dict.fromkeys(orbits)
        for key in sorted(totals):
            orbit, record = key
            delta = widths[key]-sign*totals[key]
            if delta > changes[orbit]:
                selected[orbit], changes[orbit] = record, delta
        endpoint = gain+sign*sum(changes.values())
        replay = sum(sign*widths[o, f] if selected[o] == f else g for (o, f), g in totals.items())
        if replay != endpoint:
            raise ArithmeticError("inconsistent frame extremum")
        endpoints.append(endpoint)
        policies.append(list(selected.values()))
    return gain, dict(outer_m=interval(*endpoints, scale),
                      witnessed_m=[v/scale for v in endpoints],
                      records=policies, exact=True)


def _witness(terms, x, unit, den):
    """Direct replay from the *serialized* bias floats, independent of PL curves."""
    pairs = [v.as_integer_ratio() for v in x]
    multiple = lcm(unit, *(d for _, d in pairs))
    bias = [n*(multiple//d) for n, d in pairs]
    factor, cap = multiple//unit, 5*multiple
    value = 0
    for e in terms:
        d = bias[e.j]-bias[e.i]
        value += e.weight*(min(abs(e.b*factor-d), cap)-min(abs(e.a*factor-d), cap))
    return Fraction(value, den*multiple)


def channel_pressure(terms, unit, den, gain, *, limit=LIMIT):
    functions = curves(terms, 5*unit)
    if sum(f.value(0) for i, j, f in functions) != gain:
        raise ArithmeticError("nominal mismatch")
    scale = unit*den
    pressures = {}
    for label, radius in (("0.5", unit//2), ("1", unit)):
        sides, evidence, gap, biases, splits, closed, met = [], [], [], [], [], [], []
        for sign in (-1, 1):
            bound, best, x, steps = extremum(functions, radius, sign, scale//TOLERANCE, limit)
            bias = [v/unit for v in x]
            score = _witness(terms, bias, unit, den)
            if sign*score < Fraction(sign*gain, scale):
                score, bias = Fraction(gain, scale), [0.]*5
            diff = Fraction(bound, scale)-sign*score
            if diff < 0 or bound < best or best < sign*gain:
                raise ArithmeticError("inconsistent channel extremum")
            sides.append(sign*bound)
            evidence.append(float(score))
            biases.append(bias)
            gap.append(outward(diff, 1))
            met.append(diff*TOLERANCE <= 1)
            splits.append(steps)
            closed.append(bound == best)
        pressures[label] = dict(outer_m=interval(*sides, scale), witnessed_m=evidence,
                                bias_m=biases, gap_m=gap, splits=splits, closed=closed,
                                within_target=met)
    return pressures


def channel_summary(rows: list[dict], refs: dict[str, int | None]) -> dict:
    """Sensitivity for read_seal(...)[1] and a complete local_id -> relative mm map.

    Positive gains favour candidate. Each pair of endpoints is [low, high].
    Frame witnesses align available labels to comparator, then candidate.
    Channel witnesses are additive corrections to labels in spot order 1..5.
    """
    try:
        unit, den, stats, domains = read(rows, refs)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed E014 input") from exc
    comparisons = []
    for mask, comparator, candidate in CONTRASTS:
        terms = edges(domains[mask], comparator, candidate)
        gain, frames = frame_pressure(terms, unit, den)
        channels = channel_pressure(terms, unit, den, gain)
        comparisons.append(dict(mask=mask, comparator=comparator, candidate=candidate,
                                gain_m=gain/(unit*den), one_bad_frame=frames, channel=channels))
    return dict(schema="E014.jackson_channel.1", observable="same D5", cost_m=5,
                weights_denominator=den, orbits=list(ORBITS), domains=stats,
                order=["lower", "upper"], cap_splits=LIMIT, target_gap_m=1/TOLERANCE,
                contrasts=comparisons)
