"""R255 direct checks. Impose the original error and protection on every world."""
from fractions import Fraction as F
from math import isqrt, lcm

from simplex import maximum


def bracket(v, tau, scale):
    den = lcm(v.denominator, tau.denominator)*scale
    square = int(v*den)**2 + int(tau*den)**2
    lo = isqrt(square)
    return F(lo, den), F(lo + (lo*lo != square), den)


def radius(rows, data, tau):
    h = max(abs(v) for values in data for v in values)
    for scale in (256, 2**32, 2**128):
        bounds = []
        for values in data:
            guards = [bracket(v, tau, scale) for v in values]
            for sign in (1, -1):
                # sign*a + (h-radius) <= h + sign*v, sign*a <= sqrt(...) + sign*v
                err = min(h+sign*v for v in values)
                guard = [min(g[d]+sign*v for g, v in zip(guards, values)) for d in (0, 1)]
                bounds.append((sign, err, guard))
        opt = []
        for side in (0, 1):
            constraints = []
            for k, (sign, err, guard) in enumerate(bounds):
                a = [sign*s*t for t in rows[k//2] for s in (1, -1)]
                constraints.extend(((a+[1], err), (a+[0], guard[side])))
            value, x = maximum([0]*(2*len(rows[0]))+[1], constraints)
            opt.append(h-value)
            if side == 0:
                # Check the returned shared action on the raw nonlinear constraints.
                for row, values in zip(rows, data):
                    a = sum(t*(x[2*j]-x[2*j+1]) for j, t in enumerate(row))
                    for v in values:
                        assert abs(a-v) <= opt[0] and (a-v)**2 <= v*v+tau*tau
        assert opt[0] >= opt[1]
        if opt[0] == opt[1]:
            return opt[0]
    raise AssertionError(("failed enclosure", opt))


def pair(rows, worlds, tau):
    assert all(len(z) == len(row) for z in worlds for row in rows)
    data = [[sum(F(t)*v for t, v in zip(row, z)) for z in worlds] for row in rows]
    independent = max(radius([(1,)], [values], tau) for values in data)
    return independent, radius(rows, data, tau)
