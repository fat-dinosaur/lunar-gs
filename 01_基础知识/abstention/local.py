"""Fast necessary constraints from two adjacent calibrated pixel means, no optimization."""
from fractions import Fraction as Q

from model import interval, number


def _merge(pairs):
    result = []
    for l, h in sorted(pairs):
        if h < l:
            continue
        if result and l <= result[-1][1]:
            result[-1][1] = max(result[-1][1], h)
        else:
            result.append([l, h])
    return result


def _overlap(a, b, error, cap):
    # Forced overlap of two intervals with lengths at least a, b.
    if error >= min(a, b):
        return [(Q(0), cap)]
    return [(Q(0), min(error, cap)), (a+b-error, cap)]


def strip(spec):
    """Outer intervals for h(0). First view is a calibrated vertical cut at x=0.
    A nonempty necessary enclosure is not proof that an admissible scene exists.
    """
    h, slope = number(spec["H"]), number(spec["L"])
    if h < 0 or slope < 0 or len(spec["views"]) < 2:
        raise ValueError("need nonnegative prior and two views")
    bands = [[-h, h]]
    for i, v in enumerate(spec["views"]):
        s = number(v["s"])
        dl, du = interval(v.get("shift", [0, 0]))
        start, center, end = map(number, v["edges"])
        (l0, l1), (r0, r1) = map(interval, v["mean"])
        if start >= center or end <= center or abs(s)*slope >= 1:
            raise ValueError("invalid pixel geometry")
        if min(l1, r1) < 0 or max(l0, r0) > 1:
            return []
        left, right = center-start, end-center
        dark = left*min(Q(1), l1)
        deficit = right*(1-max(Q(0), r0))
        if i == 0:
            if s or center or dl or du:
                raise ValueError("first detector must be vertical and centered at 0")
            al, ar, energy, missing = left, right, dark, deficit
            continue
        if s == 0:
            raise ValueError("need a nonzero baseline")
        m, M = 1-abs(s)*slope, 1+abs(s)*slope
        cap = h*abs(s)+max(abs(dl), abs(du))+abs(center)
        positive = _overlap(m*al, right, M*energy+deficit, cap)
        negative = _overlap(m*ar, left, M*missing+dark, cap)
        permissible = _merge(positive+[(-b, -a) for a, b in negative])
        refined = []
        for a, b in permissible:
            # d = -s h(0) + delta - center.
            z1, z2 = sorted(((dl-center-b)/s, (du-center-a)/s))
            refined.extend((max(l, z1), min(u, z2)) for l, u in bands)
        bands = _merge(refined)
    return [[str(l), str(u)] for l, u in bands]


def integral(spec, gain_outer, mean_distances):
    """Enclose gain for piecewise constant candidates on fixed query cells.

    Each distance is an upper bound on the mean absolute horizontal distance
    from the corresponding query, under the same within-cell evaluation weight.
    """
    lo, hi = interval(gain_outer)
    qs = spec["queries"]
    if len(qs) != len(mean_distances):
        raise ValueError("one distance per query required")
    width = Q(0)
    for q, raw in zip(qs, mean_distances):
        a, b, w = (number(q[k]) for k in ("a", "b", "w"))
        d = number(raw)
        if w < 0 or d < 0:
            raise ValueError("invalid weight or distance")
        width += 2*number(spec["L"])*abs(b-a)*w*d
    return [str(lo-width), str(hi+width)]


def minimax(gain_outer, update_cost=0, review_cost=None):
    """Worst-case regret. Optional review is a hypothetical oracle choosing the better action."""
    lo, hi = interval(gain_outer)
    k = number(update_cost)
    if k < 0:
        raise ValueError("negative update cost")
    costs = dict(update=max(Q(0), k-lo), retain=max(Q(0), hi-k))
    if review_cost is not None:
        c = number(review_cost)
        if c < 0:
            raise ValueError("negative review cost")
        costs["oracle_review"] = c
    return dict(worst_regret={k: str(v) for k, v in costs.items()},
                minimizers=[k for k, v in costs.items() if v == min(costs.values())])


def direction(spec, gain_outer):
    """Diagnostic line search on the fixed update. Requires a nonempty model.
    Applying any new fraction requires its own approved rule and evaluation.
    """
    lower, _ = interval(gain_outer)
    d2 = Q(0)
    for q in spec["queries"]:
        a, b, w = (number(q[k]) for k in ("a", "b", "w"))
        if w < 0:
            raise ValueError("negative weight")
        d2 += w*(b-a)**2
    if d2 == 0:
        return dict(norm2="0", safe_fraction="1", best_fraction="0", bound="0")
    slope = lower+d2
    safe = max(Q(0), min(Q(1), slope/d2))
    best = max(Q(0), min(Q(1), slope/(2*d2)))
    return dict(norm2=str(d2), safe_fraction=str(safe), best_fraction=str(best),
                bound=str(best*slope-best*best*d2))
