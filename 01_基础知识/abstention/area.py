"""Conservative two-dimensional strip certificates from calibrated area means."""
from fractions import Fraction as Q
from random import Random

from model import interval, number
from physical import measure


def _forward(cap, width0, width1, dark, deficit, m, M):
    if cap <= 0:
        return Q(0)
    if cap <= width1:
        # If the entire source pixel lies in the conflict interval, its
        # complement has at least m times its area; otherwise all of the
        # conflict interval lies in the source and the direct bound holds.
        return min(cap, max(M, cap/width0)*dark+max(Q(1), cap/(m*width0))*deficit)
    forced = max(Q(0), min(cap, width1)-max(Q(0), cap-m*width0))
    return min(cap, cap*(M*dark+deficit)/forced) if forced else cap


def area(spec):
    """Outer interval on row-averaged h(0,y), no assumptions on texture frequency."""
    L, H = number(spec["L"]), number(spec["H"])
    lo, hi = -H, H
    if H < 0 or L < 0 or len(spec["views"]) < 2:
        raise ValueError("invalid prior or missing views")
    for i, v in enumerate(spec["views"]):
        s = number(v["s"])
        dl, du = interval(v.get("shift", [0, 0]))
        l, center, r = map(number, v["edges"])
        (l0, l1), (r0, r1) = map(interval, v["mean"])
        if min(l1, r1) < 0 or max(l0, r0) > 1:
            return None
        m, M = 1-abs(s)*L, 1+abs(s)*L
        if m <= 0 or l >= center or r <= center:
            raise ValueError("invalid geometry")
        left, right = center-l, r-center
        dark = left*min(l1, Q(1))
        deficit = right*(1-max(r0, Q(0)))
        if i == 0:
            if s or center or dl or du:
                raise ValueError("first view must be vertical at x=0")
            al, ar, dark0, deficit0 = left, right, dark, deficit
            continue
        if s == 0:
            raise ValueError("nonzero baseline needed")
        pos = _forward(abs(s)*H+du-center, al, right, dark0, deficit, m, M)
        neg = _forward(abs(s)*H-dl+center, ar, left, deficit0, dark, m, M)
        low, high = sorted(((dl-center-pos)/s, (du-center+neg)/s))
        lo, hi = max(lo, low), min(hi, high)
    return [str(lo), str(hi)] if lo <= hi else None


def check_area(count=120, seed=27101):
    rng = Random(seed)
    changed, reverse = 0, 0
    for trial in range(count):
        L, H = Q(1, 2), Q(1)
        s = (Q(1), Q(-1), Q(3, 2), Q(-3, 2))[trial % 4]
        reverse += int(s < 0)
        shift = Q(rng.randint(-2, 2), 40)
        width = Q(rng.randint(2, 5), 2)
        center = -s/2+Q(rng.randint(-2, 2), 4)
        cuts = [[Q(-2), Q(0), Q(2)], [center-width, center, center+width]]
        rows = rng.randint(2, 9)
        weights = [Q(rng.randint(1, 10)) for i in range(rows)]
        total = sum(weights)
        avg = Q(0)
        obs = [[Q(0), Q(0)], [Q(0), Q(0)]]
        for weight in weights:
            h = Q(rng.randint(3, 7), 10)
            slope = Q(rng.randint(-4, 4), 8)
            avg += h*weight/total
            # Distinct row radiances with arbitrary subcell discontinuities.
            cut = Q(rng.randint(-2, 2), 40)
            knots = [Q(-25), Q(-1), cut, Q(1), Q(25)]
            parts = []
            for i, (x, t) in enumerate(zip(knots, knots[1:])):
                v = Q(rng.randint(0, 5), 100)
                v = v if i < 2 else 1-v
                parts.append((x, t, h+slope*x, h+slope*t, v, v))
            for i, (angle, delta) in enumerate(((Q(0), Q(0)), (s, shift))):
                actual = measure(parts, angle, delta, cuts[i])
                for k, val in enumerate(actual):
                    obs[i][k] += val*weight/total
        views = [dict(s=str(t), shift=["-1/20", "1/20"] if i else [0, 0],
                      edges=list(map(str, cuts[i])), mean=[[str(q), str(q)] for q in obs[i]])
                 for i, t in enumerate((0, s))]
        low, high = interval(area(dict(H=str(H), L=str(L), views=views)))
        assert low <= avg <= high
        a, b = Q(rng.randint(-5, 5), 10), Q(rng.randint(-5, 5), 10)
        gain = (avg-a)**2-(avg-b)**2
        bounds = sorted(2*(b-a)*t+a*a-b*b for t in (low, high))
        assert bounds[0] <= gain <= bounds[1]
        changed += int(high-low < 2*H)
    return dict(trials=count, seed=seed, negative_angle=reverse, narrower_than_prior=changed)


def sawtooth():
    result = []
    eta = Q(1, 2)
    for count in (1, 4, 16, 64, 256):
        parts = []
        delta = eta/(2*count)
        for i in range(count):
            left, mid, right = Q(i, count), Q(2*i+1, 2*count), Q(i+1, count)
            parts.extend([(left, mid, Q(0), -delta, Q(1), Q(1)),
                          (mid, right, -delta, Q(0), Q(0), Q(0))])
        y1 = measure(parts, Q(1), Q(0), [Q(0), Q(1)])[0]
        y0 = measure(parts, Q(0), Q(0), [Q(0), Q(1)])[0]
        assert y1-y0 == eta/2 and y1-y0 <= delta+eta/2
        result.append(dict(periods=count, position_error=str(delta),
                           derivative_error=str(eta), mean_change=str(y1-y0)))
    return result
