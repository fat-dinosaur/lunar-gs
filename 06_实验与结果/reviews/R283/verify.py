"""R283: deterministic, exact checks. Python 3.12, standard library only."""

from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path


def require(condition, *details):
    if not condition:
        raise AssertionError(details)


def poly_certificate():
    # Compute -L^-1 * D1 D2 D3 D4 E * J/(A L) by sparse convolution.
    # Coefficient keys are the powers of R0, C0, L, in this order.
    one, r, c, ell = ({idx: 1} for idx in
                      ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)))

    def add(*args):
        out = defaultdict(int)
        for arg in args:
            for key, val in arg.items():
                out[key] += val
        return {key: val for key, val in out.items() if val}

    def mul(*args):
        out = one
        for arg in args:
            if isinstance(arg, int):
                out = {key: arg * val for key, val in out.items()}
                continue
            result = defaultdict(int)
            for (i, j, k), x in out.items():
                for (a, b, d), y in arg.items():
                    result[i+a, j+b, k+d] += x*y
            out = dict(result)
        return out

    e = add(mul(2, one), mul(3, c))
    s = add(mul(2, one), c)
    x, y = mul(2, r), add(mul(6, one), mul(4, r))
    h = mul(3, add(one, r), e, add(one, ell))
    den = [add(h, mul(add(mul(4, one), mul(3, c)), y, ell)),
           add(h, mul(-1, c, y, ell)), add(h, mul(-1, s, x, ell)),
           add(mul(e, add(one, ell)), mul(s, ell)), e]
    num = [mul(7, y), mul(9, y), mul(16, x), mul(-23, one), mul(-9, one)]
    raw = add(*(mul(-1, n, *den[:i], *den[i+1:]) for i, n in enumerate(num)))
    coeff = {(i, j, k-1): val for (i, j, k), val in raw.items()}
    require(set(coeff) == set(itertools.product(range(4), range(5), range(4))))
    special = {(3, 0): [96*17, 96*(11-6*17), 96*(9*17-6*11), 96*9*11],
               (3, 1): [80*141, -80*283, 80*867, 80*747]}
    require(283**2 < 4*867*141)
    other = []
    for (i, j, k), val in coeff.items():
        if (i, j) in special:
            require(val == special[i, j][k])
        else:
            require(val > 0)
            other.append(val)

    # Independently interpolate the cleared identity on a tensor grid.
    # After division by L, both cleared expressions have degrees <= (3,4,3).
    # Also compare the original J at valid, strictly positive parameters.
    count = 0
    for R, C, L in itertools.product(range(4), range(1, 6), range(1, 5)):
        theta = 1 + F(C, 2*(1+C))
        p = F(L, 1+L)/theta
        a = p * F(2*R, 3*(1+R))
        b = 2*p-a
        terms = [(7, b, 3-theta), (9, b, 1-theta), (16, a, theta-2),
                 (-23, p, 2-theta), (-9, p, -theta)]
        j0 = sum(weight*q/(1+k*q) for weight, q, k in terms)
        def value(poly):
            return sum(v*R**i*C**j*L**k for (i, j, k), v in poly.items())
        prod = math.prod(value(d) for d in den)
        require(-j0*prod == value(coeff)*2*(1+C)*L**2, R, C, L)
        count += 1
    return {"coefficients": len(coeff), "other_min": min(other),
            "special_low_to_high": list(special.values()), "identity_checks": count}


SIGNS = (1, -1, -1, 1)
TOL = F(1, 10**23)


def row(*values):
    return tuple(map(F, values))


def plane(a):
    require(all(isinstance(x, F) and x > 0 for x in a), a)
    require(sum(sign/x for sign, x in zip(SIGNS, a, strict=True)) == 0, a)


def corners(intervals):
    """Find all witness worlds by solving one free inverse depth at a time."""
    box = [row(*interval) for interval in intervals]
    worlds = set()
    for j in range(4):
        for fixed in itertools.product(*(box[i] for i in range(4) if i != j)):
            a = list(fixed)
            a.insert(j, None)
            q = -SIGNS[j]*sum(SIGNS[i]/a[i] for i in range(4) if i != j)
            if q > 0 and box[j][0] <= 1/q <= box[j][1]:
                a[j] = 1/q
                plane(a)
                worlds.add(tuple(a))
    require(worlds)
    out = sorted(worlds)
    require(box == [(min(col), max(col)) for col in zip(*out)])
    return out


def roots(x):
    """Rational enclosure with exact equality when x is a rational square."""
    n = math.isqrt(x.numerator)
    d = math.isqrt(x.denominator)
    if F(n, d)**2 == x:
        return F(n, d), F(n, d)
    grid = 1 << 192
    k = math.isqrt(x.numerator * grid**2 // x.denominator)
    lo, hi = F(k, grid), F(k+1, grid)
    require(lo**2 < x < hi**2)
    return lo, hi


def direct(b, worlds, tau, action, radius, shared):
    if shared:
        plane(action)
    require(all(x > 0 for x in action))
    for world in worlds:
        for old, z, a in zip(b, world, action, strict=True):
            require((a-z)**2 <= (old-z)**2+tau**2)
            require(abs(a-z) <= radius)


def solve(b, worlds, tau, radius, outward, shared=True):
    # Intersect the original world constraints, including every non-endpoint.
    cols = list(zip(*worlds))
    intervals = []
    for old, col in zip(b, cols, strict=True):
        lo, hi = F(0), min(col)+radius
        for z in col:
            allowed = min(radius, roots((old-z)**2+tau**2)[int(outward)])
            lo = max(lo, z-allowed)
            hi = min(hi, z+allowed)
        if lo > hi:
            return None
        intervals.append((1/hi, 1/lo if lo else None))

    q = [lo for lo, _ in intervals]
    if shared:
        sides = ((0, 3), (1, 2))
        target = max(q[i]+q[j] for i, j in sides)
        for i, j in sides:
            missing = target-q[i]-q[j]
            for k in (i, j):
                top = intervals[k][1]
                d = missing if top is None else min(missing, top-q[k])
                q[k] += d
                missing -= d
            if missing:
                return None
    action = tuple(1/x for x in q)
    if not outward:
        direct(b, worlds, tau, action, radius, shared)
    return action


def scene(b, worlds, tau, lower, upper, *, ratio=None, exact=None):
    b = row(*b)
    plane(b)
    for world in worlds:
        plane(world)
    vals = b + sum((tuple(a) for a in worlds), ())
    k = max(vals)/min(vals)
    if ratio is not None:
        require(k == ratio, k, ratio)
    require(solve(b, worlds, tau, F(1), False, False))
    require(solve(b, worlds, tau, 1-TOL, True, False) is None)
    require(solve(b, worlds, tau, lower, True) is None, lower, b)
    require(solve(b, worlds, tau, upper, False), upper, b)
    if exact:
        direct(b, worlds, tau, row(*exact), upper, True)
    return k


def box(a, b, width=F(2)):
    p = width/(a*(a+width))
    w = min(F(2), b*b*p/(1+b*p))
    return corners([(a, a+width), (a, a+width), (b, b+width), (b-w, b)])


def fixed_checks():
    result = {}
    # R271 denominator counterexample with truth-only depth limits.
    radius = F(438899, 159607)
    require((200+1)*(200+radius) > 200*(200+radius))
    k = scene((F(405, 4), 100, F(16200, 79), 200),
              [row(100, 100, 200, 200), row(F(405, 4), F(405, 4), 200, 200)],
              F(1, 4), radius-TOL, radius,
              exact=(101, F(401, 4), 200+radius, F(799, 4)))
    require(k > 2)
    require(2*(1+F(1, 8))/(1-F(1, 64)) == F(16, 7))
    result["truth_only_R"] = str(radius)

    k = F(6)
    a = F(4)
    t = F(5, 4)
    radius = F(1175, 604)
    scene((4, 6, 8, 24), box(a, a+2), t, radius-TOL, radius, ratio=k,
          exact=row(F(21, 4), F(19, 4), F(27, 4), F(3591, 604)))
    result["original_R"] = str(radius)

    w = F(31, 20)
    b = 2/(k/(w+4)+1/(w+2))
    worlds = corners([(w, w+2)]*3+[(w+2, w+4)])
    lo, hi = F(1963, 1000), F(1964, 1000)
    scene((w+2, b, b, (w+4)/k), worlds, t, lo, hi, ratio=k)
    require(lo > radius)
    result["other_direction_R"] = [str(lo), str(hi)]

    t = F(1329, 1000)
    B = 3-t
    val = 1/(1/(a+2-t)+1/(a+4-t)-1/(a+t))-a
    require(val < B)
    scene((4, 6, 8, 24), box(a, a+2), t, val-TOL, val, ratio=k)
    a = F(403, 100)
    p = 2/(a*(a+2))
    c = 1/(1/(k*a)+p)
    hi = F(1672, 1000)
    scene((a, a+2, c, k*a), box(a, a+2), t, B, hi, ratio=k)
    result["crossing_original_R"] = str(val)
    result["crossing_adjusted_R"] = [str(B), str(hi)]

    t = F(73, 50)
    d = 2-t
    W = 2*(t-d)**2/(3-2*t)-2-3*d
    h = F(1, 2)
    require(h**2 > 9-6*t and W == F(877, 50) and W > max(h, 2*d))
    E = 3*(3*d+h)*(W+3*d)/(W*(W-h))
    J = (t-1)/d-t/(d*(W/2+t))
    require(E < F(41, 100) and J > F(76, 100)**2)
    require((k*E+1+E)**2 < k**2*J)
    result["plateau_upper_E"] = str(E)
    result["plateau_J"] = str(J)
    return result


def family_checks():
    a = F(10**9)
    eps = F(1, 10**4)
    count = defaultdict(int)
    for k in row(F(3, 2), 2, 6):
        for t in row(0, F(2, 5), F(99, 100), 1):
            d = 1+t
            p = d/(a*(a+d))
            b = 1/(1/(k*a)+p)-d
            radius = min(1+2*k**2, 3+(1-t)*k**2)
            scene((a, a+d, b+d, k*a), box(a, b, d), t,
                  radius-(TOL if t == 1 else eps), radius, ratio=k)
            count["theta_le_one"] += 1
        for t in row(F(17, 16), F(9, 8), F(5, 4), F(149, 100)):
            B, C = 3-t, 4-t-2*(t-1)*k**2
            c = 1/(1/(k*a)+2/(a*(a+2)))
            radius = max(B, C)
            for key, b in (("limit_B", a+2), ("limit_C", c-2)):
                if (key == "limit_B" and C > B) or (key == "limit_C" and B > C):
                    continue
                scene((a, a+2, c, k*a), box(a, b), t,
                      radius-eps, radius+eps, ratio=k)
                count[key] += 1
        for t in row(F(3, 2), 2, 5):
            radius = F(3, 2)
            scene((k*a,)*4, box(a, a+2), t, radius-eps, radius, ratio=k)
            count["large_budget"] += 1
    for t in row(F(101, 100), F(4, 3), F(149, 100), F(3, 2), 2):
        target = max(6-3*t, F(3, 2))
        for w in row(1000, 10**9):
            vs = corners([(w, w+2)]*3+[(w+2, w+4)])
            y0 = 1/(2/w-1/(w+2))
            beta = min(t, F(3, 2))
            bound = w+4-1/(2/(w+beta)-1/(w+2-beta))
            require(bound == target-2*(2*beta-2)**2/(w+4-3*beta))
            scene((w+2, w, w, y0), vs, t, bound-TOL, target-TOL,
                  ratio=(w+4)/y0)
            count["blind"] += 1
    return dict(count)


if __name__ == "__main__":
    report = {"polynomial": poly_certificate(), "fixed": fixed_checks(),
              "families": family_checks()}
    content = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(content, end="")
    if sys.argv[1:] == ["--verify"]:
        require(content == Path(__file__).with_name("checks.json").read_text(encoding="utf-8"))
    else:
        require(not sys.argv[1:])
