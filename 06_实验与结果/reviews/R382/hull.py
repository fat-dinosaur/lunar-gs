"""Exact lower hull construction and separately checkable LP certificates."""
from fractions import Fraction as Q
from math import prod
from typing import NamedTuple


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


class LP(NamedTuple):
    c: tuple       # Signed costs, in the selected order
    low: tuple
    high: tuple
    L: Q           # Coverage, NOT reciprocal
    U: Q


class Certificate(NamedTuple):
    r: Q           # Minimum signed moment / coverage
    x: tuple
    t: Q
    k: Q           # Equality multiplier
    v: Q           # Signed t bound multiplier
    delta: tuple   # Positive = lower row, negative = upper row


def attainable(p):
    require(len(p.c) == len(p.low) == len(p.high), "dimensions")
    require(all(isinstance(i, (Q, int)) for group in (*p[:3], p[3:]) for i in group),
            "rational values required")
    require(0 <= p.L <= p.U <= 1 and all(0 <= a <= b <= 1 for a, b in zip(p.low, p.high)),
            "invalid box")
    amin = max(p.L, 1-prod((1-a for a in p.low), start=Q(1)))
    amax = min(p.U, 1-prod((1-a for a in p.high), start=Q(1)))
    return amax > 0 and amin <= amax


def primal(p, x, t):
    """Check the normalized variables and reconstruct the original forward model."""
    require(len(x) == len(p.c) and sum(x) == 1 and t >= 1 and p.L*t <= 1 <= p.U*t, "mass")
    rem, front, moment = t, Q(1), Q(0)
    for c, l, h, a in zip(p.c, p.low, p.high, x):
        require(0 <= a <= 1 and rem >= 0 and l*rem <= a <= h*rem, "row")
        opacity = Q(a)/rem if rem else Q(l)
        require(l <= opacity <= h and front*opacity*t == a, "inverse")
        moment += front*opacity*c
        front *= 1-opacity
        rem -= a
    require((1-front)*t == 1, "roundtrip")
    return moment*t


def verify(p, cert):
    """No hull, optimization call or use of an assumed switch pattern."""
    if cert is None:
        require(not attainable(p), "incorrect infeasibility")
        return
    r, x, t, k, v, delta = cert
    require(all(isinstance(a, (Q, int)) for a in (r, *x, t, k, v, *delta)), "inexact")
    require(len(delta) == len(p.c) and primal(p, x, t) == r, "primal")
    require((not v) or (v > 0 and p.U*t == 1) or (v < 0 and p.L*t == 1), "t sign")
    a = [lo if d >= 0 else hi for d, lo, hi in zip(delta, p.low, p.high)]
    terms = [d*b for d, b in zip(delta, a)]
    require(v == sum(terms) and k+v*t == r, "t column or duality gap")
    rem = t
    for i, c in enumerate(p.c):
        require(c == k+delta[i]+sum(terms[i+1:]), "x stationarity")
        require(delta[i]*(x[i]-a[i]*rem) == 0, "complementarity")
        rem -= x[i]


def lower(points):
    line = []
    for x in sorted(points, key=lambda row: (row[0], row[1])):
        if line and x[0] == line[-1][0]:
            continue
        while len(line) >= 2:
            a, b = line[-2:]
            if (b[1]-a[1])*(x[0]-b[0]) < (x[1]-b[1])*(b[0]-a[0]):
                break
            line.pop()
        line.append(x)
    return line


def solve(p):
    if not attainable(p):
        return None
    line = [(Q(0), Q(0), ())]
    for c, l, h in reversed(list(zip(p.c, p.low, p.high))):
        line = lower((a+(1-a)*m, a*c+(1-a)*z, (a, *(w*(1-a) for w in weights)))
                     for a in (Q(l), Q(h)) for m, z, weights in line)
    candidates = [a for a in line if p.L <= a[0] <= p.U and a[0] > 0]
    for a, b in zip(line, line[1:]):
        for cut in (p.L, p.U):
            if a[0] < cut < b[0]:
                mix = (cut-a[0])/(b[0]-a[0])
                w = tuple(s+(t-s)*mix for s, t in zip(a[2], b[2]))
                candidates.append((Q(cut), a[1]+mix*(b[1]-a[1]), w))
    coverage, moment, w = min(candidates, key=lambda row: row[1]/row[0])
    r = k = moment/coverage
    for mass, value, _ in line:
        if mass < coverage:
            k = max(k, (moment-value)/(coverage-mass))
        if mass > coverage:
            k = min(k, (value-moment)/(mass-coverage))
    v, multipliers = Q(0), []
    for c, lo, hi in reversed(list(zip(p.c, p.low, p.high))):
        d = c-k-v
        v += d*(lo if d >= 0 else hi)
        multipliers.append(d)
    return Certificate(r, tuple(a/coverage for a in w), 1/coverage, k, v,
                       tuple(reversed(multipliers)))


def certified(p):
    ans = solve(p)
    verify(p, ans)
    return ans


def identity(p, cert, x, t):
    """Exact error budget at any trial vector; feasibility is not assumed."""
    delta = cert.delta
    row_terms, rem = [], t
    for a, d, lo, hi in zip(x, delta, p.low, p.high):
        row_terms.append(d*(a-rem*(lo if d >= 0 else hi)))
        rem -= a
    obj = sum(v*c for v, c in zip(x, p.c))
    eq = cert.k*(sum(x)-1)
    bound = cert.v*(t-cert.t)
    require(obj-cert.r == eq+bound+sum(row_terms), "gap decomposition")
    return obj, eq, bound, row_terms
