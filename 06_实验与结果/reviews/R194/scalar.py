"""Directed fixed-point intervals, including division, sqrt, exp(negative) and log."""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import json

D = 10**30
HERE = Path(__file__).resolve().parent


class I:
    def __init__(self, lo, hi):
        assert lo <= hi
        self.lo, self.hi = lo, hi

    def __add__(self, v):
        v = number(v)
        return I(self.lo+v.lo, self.hi+v.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, v):
        return self+-number(v)

    def __rsub__(self, v):
        return number(v)+-self

    def __mul__(self, v):
        v = number(v)
        vals = (self.lo*v.lo, self.lo*v.hi, self.hi*v.lo, self.hi*v.hi)
        return I(min(vals)//D, -((-max(vals))//D))

    __rmul__ = __mul__

    def __truediv__(self, v):
        v = number(v)
        assert v.lo > 0
        return self*I(D*D//v.hi, -((-D*D)//v.lo))

    def __rtruediv__(self, v):
        return number(v)/self

    def __pow__(self, n):
        assert n == 2
        return self*self

    def sqrt(self):
        assert self.lo >= 0
        return I(isqrt(self.lo*D), isqrt(self.hi*D)+1)

    def exp(self):
        # Degree 28, followed by four squarings. 2/(29! 2^29) < 1e-30.
        assert -8*D <= self.lo and self.hi <= 8*D
        result = number(1)
        for k in range(28, 0, -1):
            result = 1+(self*result)/(16*k)
        result += I(-1, 1)
        for _ in range(4):
            result *= result
        return result

    def log(self):
        # atanh expansion, omitted terms <= 2*(1/3)^69/(1-1/9) < 1e-30
        assert D//2 <= self.lo and self.hi <= 2*D
        x = (self-1)/(self+1)
        y = x*x
        r = number(0)
        for k in range(67, 0, -2):
            r = r*y+number(F(1, k))
        return 2*x*r+I(-1, 1)

    def bound(self, lo, hi):
        assert self.lo >= number(lo).hi and self.hi <= number(hi).lo, (self, lo, hi)
        return self

    def endpoints(self, n=10):
        e = 10**n
        return self.lo*e//D, -((-self.hi*e)//D)

    def __repr__(self):
        return str([self.lo/D, self.hi/D])


def number(v):
    if isinstance(v, I):
        return v
    assert not isinstance(v, float)
    val = F(v)*D
    return I(val.numerator//val.denominator, -((-val.numerator)//val.denominator))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def unit(x):
    n = dot(x, x).sqrt()
    return tuple(t/n for t in x)


def data():
    path = HERE.parents[2]/"04_月球数据"/"ratio_geometry"/"vectors.json"
    row, = [r for r in json.loads(path.read_text(encoding="utf-8"), parse_float=F) if r["k"] == 0]
    first = row["views"][0]
    s, v = (unit(tuple(map(number, first[key]))) for key in ("s", "v"))
    (a, b, _), (c, d, _) = first["J"]
    B = ((d, -b), (-c, a))
    assert all(sum(map(abs, r))/abs(a*d-b*c) < F(".676") for r in B)
    return s, v, tuple(tuple(number(x/(a*d-b*c)) for x in r) for r in B)


S, V, B = data()
OLD = (S, (-S[0], S[1], S[2]))
AX = unit(V[:2])
AY = (-AX[1], AX[0])
A = (dot(V[:2], V[:2]).sqrt()/V[2]).bound(".381", ".383")


def coeff(s):
    m = tuple(dot(s[:2], b)/(s[2]*A) for b in (AX, AY))
    n = tuple(dot((s[0]+V[0], s[1]+V[1]), b)/((s[2]+V[2])*A) for b in (AX, AY))
    return m, n
