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


if __name__ == "__main__":
    print(json.dumps(poly_certificate(), indent=2))
