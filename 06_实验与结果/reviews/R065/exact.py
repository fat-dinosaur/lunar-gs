"""R065. Arithmetic independent of the implementation under review."""
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2]/"01_基础知识"/"psf_affine_limit"
ONE = 10**78
ROUND = 10**55
ETA = Q(1, 10**47)
SIG = Q(3, 4)


def require(fact, *details):
    if not fact:
        raise ArithmeticError(details)


def down(value, places=18):
    k = 10**places
    t = Q(value)*k
    n = t.numerator//t.denominator
    return ("-" if n < 0 else "")+str(abs(n)//k)+"."+str(abs(n)%k).zfill(places)


def up(value, places=18):
    lo = down(-Q(value), places)
    return lo.lstrip("-") if lo.startswith("-") else "-"+lo


def bounds(v, err, digits):
    return [down(v-err, digits), up(v+err, digits)]


def check_interval(v, err, stored):
    require(Q(stored[0]) < v-err <= v+err < Q(stored[1]), stored, bounds(v, err, 30))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def scaled_atan(j, terms=70):
    # Enclose atan(1/j) between two adjacent alternating sums.
    a = sum(Q((-1)**n, j**(2*n+1)*(2*n+1)) for n in range(terms))
    b = a+Q((-1)**terms, j**(2*terms+1)*(2*terms+1))
    return min(a,b), max(a,b)


a0, a1 = scaled_atan(5)
b0, b1 = scaled_atan(239)
PI_LO, PI_HI = 16*a0-4*b1, 16*a1-4*b0
BASE = isqrt(ONE**2//(2*PI_HI))
require(2*BASE**2*PI_HI <= ONE**2 < 2*(BASE+1)**2*PI_LO)


def series(x2, offset):
    """Enclose sum prod_{k<=n} x²/(2k+offset), in units of 1/ONE."""
    num, den = x2.numerator, x2.denominator
    low = high = total_lo = total_hi = ONE
    for n in range(1, 3000):
        div = (2*n+offset)*den
        low = (num*low)//div
        high = (num*high+div-1)//div
        total_lo += low
        total_hi += high
        if high <= 2 and 2*num <= div:
            return total_lo, total_hi+2
    raise ArithmeticError("outside series range")


def central(lo, hi):
    z = Q(round(lo*ROUND), ROUND)
    require(lo <= hi and max(z-lo, hi-z) < Q(1, ROUND))
    return z


@lru_cache(None)
def positive(x):
    require(0 <= x <= 32)
    a, b = series(x*x, 0)
    phi1, phi2 = Q(BASE, b), Q(BASE+1, a)
    lo, hi = series(x*x, 1)
    return (central(phi1, phi2),
            central(Q(1,2)+x*phi1*lo/ONE, Q(1,2)+x*phi2*hi/ONE))


def raw(t):
    x = t/SIG
    phi, cdf = positive(abs(x))
    if x < 0:
        cdf = 1-cdf
    return phi/SIG, cdf, t*cdf+SIG*phi


@lru_cache(None)
def values(t):
    # K', K and F. Each point is within 100/ROUND on |t| <= 23.
    t = Q(t)
    require(abs(t) <= 23)
    return tuple(x-y for x,y in zip(raw(t+Q(1,2)), raw(t-Q(1,2)), strict=True))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def rowsum(a):
    return max(sum(map(abs,r)) for r in a)


def product(a,b):
    cols = list(zip(*b,strict=True))
    return [[dot(r,c) for c in cols] for r in a]


def defect(a,b):
    c = product(a,b)
    for j in range(len(c)):
        c[j][j] -= 1
    return rowsum(c)


def preconditioner(a):
    """Only a source of candidate rationals. Its defect must be checked separately."""
    import mpmath as mp
    with mp.workdps(90):
        u = mp.matrix([[mp.mpf(x.numerator)/x.denominator for x in row] for row in a])**-1
        return [[Q(int(mp.nint(u[i,j]*ROUND)), ROUND) for j in range(len(a))]
                for i in range(len(a))]
