"""E020 optional sensitivity interfaces. Only supplied public dictionaries are consumed."""
from collections import Counter
from fractions import Fraction as F
from math import lcm

from .population import (METHODS, ORBITS, PAIRINGS, observations, references, require, _number)
from .score import _scale, _support

# The grid of displaced D5 measurements exists only on the all-ten support.
HORIZONTAL = tuple(("common", b, a) for _, b, a in PAIRINGS)


def _inputs(rows, records):
    beams, eligible, order, edges = observations(rows)
    refs, _ = references(order, eligible, records)
    same = [e for e in edges if e.kind == "same"]
    return beams, refs, same, lcm(*(e.denominator for e in same))


def _terms(beams, refs, same, domain, den):
    unit, scaled = _scale(beams, domain, "disc")
    _, weights, data = _support(beams, refs, same, domain, "disc", unit, scaled, den)
    terms, mass = [], Counter()
    for e, w in weights.items():
        a, b = beams[e.a], beams[e.b]
        terms.append((e.orbit, a["record"], a["spot"]-1, b["spot"]-1, w, data[e][0]))
        mass[e.orbit] += w
    return unit, terms, dict(evaluated=len(terms), unevaluated=len(same)-len(terms),
                             coverage=sum(weights.values())/den,
                             unavailable_mass=(den-sum(weights.values()))/den,
                             coverage_numerator=sum(weights.values()),
                             by_orbit_numerator=[mass[o] for o in ORBITS])


def channel_summary(rows, records):
    """Same-frame D5, per-orbit one-frame envelope and five common channel shifts."""
    from jackson_channel import LIMIT, TOLERANCE, channel_pressure, frame_pressure
    from jackson_channel.inputs import Edge as Term

    beams, refs, same, den = _inputs(rows, records)
    domains, result = {}, []
    for d in ("common6", "common"):
        unit, terms, domains[d] = _terms(beams, refs, same, d, den)
        for mask, comparator, candidate in PAIRINGS:
            if mask != d:
                continue
            left, right = METHODS.index(comparator), METHODS.index(candidate)
            pairs = [Term(o, f, i, j, w, v[left], v[right]) for o, f, i, j, w, v in terms]
            gain, frames = frame_pressure(pairs, unit, den, orbits=ORBITS)
            channels = channel_pressure(pairs, unit, den, gain)
            result.append(dict(mask=d, comparator=comparator, candidate=candidate,
                               gain_m=gain/(unit*den), exact_gain_m=str(F(gain, unit*den)),
                               one_bad_frame=frames, channel=channels))
    return dict(schema="E020.eimmart_channel.1", observable="same D5", cost_m=5,
                weights_denominator=den, orbits=list(ORBITS), domains=domains, contrasts=result,
                order=["lower", "upper"], cap_splits=LIMIT, target_gap_m=1/TOLERANCE)


def _flags(beam):
    last = (True, True)
    flags = {}
    for r, u, v in ((3, 4, 13), (6, 0, 17)):
        entry = beam["pressure"][str(r)]
        circle, box, n = entry["circle_full"], entry["box_full"], entry["nodes_full"]
        require(type(circle) is type(box) is bool and box <= circle <= beam["common"]["disc_full"]
                and circle <= last[0] and box <= last[1], "non-nested pressure")
        require(entry["slice"] == [u, v] and type(n) is int and 0 <= n <= (v-u)**2 and
                (not box or n == (v-u)**2), "pressure count")
        for field in ("interpolation_m", "numerical_m"):
            bound = entry[field]
            if box:
                require(type(bound) is list and len(bound) == 10 and
                        all(_number(x) and x >= 0 for x in bound), "invalid allowance")
            else:
                require(bound is None, "unproved allowance")
        last = flags[r] = circle, box
    return flags


def horizontal_plan(rows, records):
    """Receipt-only support and exact zero offsets. No grid loading or displacement claim."""
    beams, refs, same, den = _inputs(rows, records)
    flags = {k: _flags(s) for k, s in beams.items()}
    unit, terms, nominal = _terms(beams, refs, same, "common", den)
    anchors = []
    for mask, b, a in HORIZONTAL:
        i, j = METHODS.index(b), METHODS.index(a)
        gain = sum(w*(min(5*unit, abs(v[i]))-min(5*unit, abs(v[j]))) for *_, w, v in terms)
        anchors.append(dict(mask=mask, comparator=b, candidate=a, gain_m=gain/(unit*den),
                            exact_gain_m=str(F(gain, unit*den))))
    radii = {}
    for radius in (3, 6):
        counts, masses = Counter(), Counter()
        for e in same:
            a, b = e.a, e.b
            ok = refs[a] is not None and refs[b] is not None
            six, ten = (beams[a][d]["disc_full"] and beams[b][d]["disc_full"]
                        for d in ("common6", "common"))
            circle, box = (flags[a][radius][j] and flags[b][radius][j] for j in (0, 1))
            for field, chosen in dict(all=True, common6=six, common=ten, reference=ok,
                                      nominal=ten and ok, circle=circle, circle_reference=circle and ok,
                                      box=box, core=box and ok, lost_nominal_to_core=ten and ok and not box,
                                      lost_6_to_10=six and not ten, missing_reference=not ok).items():
                counts[field, e.orbit] += int(chosen)
                masses[field, e.orbit] += (den//e.denominator)*int(chosen)
        radii[str(radius)] = {
            field: dict(count=sum(counts[field, o] for o in ORBITS),
                        mass=str(F(sum(masses[field, o] for o in ORBITS), den)),
                        by_orbit_count=[counts[field, o] for o in ORBITS],
                        by_orbit_numerator=[masses[field, o] for o in ORBITS])
            for field in sorted({f for f, _ in counts})}
        require(radii[str(radius)]["nominal"]["count"] == nominal["evaluated"] and
                radii[str(radius)]["nominal"]["by_orbit_numerator"] == nominal["by_orbit_numerator"],
                "zero offset support")
    return dict(schema="E020.horizontal_plan.1", mask="common", diameter_m=5, cap_m=5,
                orbits=list(ORBITS), methods=list(METHODS), weights_denominator=den,
                axis_m=[.75*i for i in range(-8, 9)], axes=["south", "east"],
                contrasts=anchors, radii=radii, computed_displaced_bounds=False)
