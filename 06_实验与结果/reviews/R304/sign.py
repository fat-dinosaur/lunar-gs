"""Exact rational checks around two illustrative differential-error thresholds."""
from fractions import Fraction as Q
from itertools import product
from math import factorial, isqrt
from model import strip

# Decimal in R287 metadata. No floating point input in this module.
F = Q("2073.606492738691")
EPS = Q(2, 5)


def atan_inverse(k):
    a = sum(Q((-1)**i, (2*i+1)*k**(2*i+1)) for i in range(18))
    return a, a+Q(1, 37*k**37)


def sin_one():
    a, b = atan_inverse(5)
    c, d = atan_inverse(239)
    lo, hi = (16*a-4*d)/180, (16*b-4*c)/180
    def approx(x, count):
        return sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(count))
    return approx(lo, 6), approx(hi, 7)


SIN = sin_one()


def sqrt_bounds(x):
    scale = 10**24
    k = isqrt((x.numerator*scale**2)//x.denominator)
    return Q(k, scale), Q(k+1, scale)


def strictly_negative(m, gamma, d=160):
    """Angle to n0=(-1,0,-sqrt(3))/2 exceeds pi/2 + one degree at every vertex."""
    if not (0 <= gamma <= 2*EPS):
        raise ValueError("gamma")
    root = sqrt_bounds(Q(3))
    # Use a direct enumeration, also check the vertices against the general model.
    verts = {(EPS, EPS), (-EPS, -EPS), (EPS, EPS-gamma), (-EPS, -EPS+gamma),
             (EPS-gamma, EPS), (-EPS+gamma, -EPS)}
    if set(strip(EPS, gamma)) != verts:
        raise ArithmeticError("vertices")
    for (e1, e2), cx, cy in product(verts, (-EPS, EPS), (-EPS, EPS)):
        x = m*(d+e1)+cx*(e1-e2)
        y = cy*(e1-e2)
        z = F*(e1-e2)
        v = sqrt_bounds(x*x+y*y+z*z)
        lo = x+min(r*z for r in root)-2*SIN[1]*v[1]
        hi = x+max(r*z for r in root)-2*SIN[0]*v[0]
        if hi < 0:
            return False
        if lo <= 0:
            raise ArithmeticError("insufficient enclosure")
    return True


def bracket(m):
    lo, hi = 0, 800000
    grid = 10**6
    if not strictly_negative(m, Q(lo)) or strictly_negative(m, Q(hi, grid)):
        raise ArithmeticError("no change")
    while hi-lo > 1:
        mid = (lo+hi)//2
        if strictly_negative(m, Q(mid, grid)):
            lo = mid
        else:
            hi = mid
    return lo, hi


if __name__ == "__main__":
    for gap in (4, 16):
        print(gap, bracket(gap), "millionths of a pixel: strictly negative, then possible positive")
