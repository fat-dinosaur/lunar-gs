"""Standard library fixed-point Gaussian approximations. Error proof in finite.md."""
from math import isqrt, comb
from fractions import Fraction as Q
from functools import lru_cache

ERROR = Q(1,10**40)
SCALE = 10**150
OUTPUT = 10**44
SIGMA = Q(3,4)
HALF = Q(1,2)
PI_LO = sum(Q(3*comb(2*k,k), 16**k*(2*k+1)) for k in range(112))
PI_HI = PI_LO + Q(4,4**112)
assert PI_HI - PI_LO < Q(1,10**65)
C0 = Q(isqrt((SCALE*SCALE*PI_HI.denominator)//(2*PI_HI.numerator)), SCALE)


def quantize(x):
    return Q(round(x*OUTPUT), OUTPUT)


@lru_cache(maxsize=12000)
def normal(x):
    """Positive-term series, inverting exp(t^2/2) at the end."""
    if x < 0:
        cdf, phi = normal(-x)
        return 1-cdf, phi
    t = x / SIGMA
    if t >= 16:
        return Q(1), Q()
    q = t*t
    a, b = q.numerator, q.denominator
    f = g = e = s = SCALE
    for k in range(1,769):
        f = f*a // (b*(2*k))
        g = g*a // (b*(2*k+1))
        e += f
        s += g
        if f == 0 and g == 0:
            break
    phi = C0*SCALE/e
    return quantize(HALF+C0*t*s/e), quantize(phi)


@lru_cache(maxsize=10000)
def kernel(x):
    x = abs(Q(x))
    return normal(x+HALF)[0] - normal(x-HALF)[0]


@lru_cache(maxsize=4000)
def cdf(x):
    x = Q(x)
    if abs(x) > 13:
        return Q(int(x>0))
    def primitive(y):
        c,p = normal(y)
        return y*c + SIGMA*p
    return quantize(primitive(x+HALF) - primitive(x-HALF))


def inverse(a):
    n = len(a)
    t = [list(row)+[Q(i==j) for j in range(n)] for i,row in enumerate(a)]
    for i in range(n):
        k = next(k for k in range(i,n) if t[k][i])
        t[k],t[i] = t[i],t[k]
        t[i] = [v/t[i][i] for v in t[i]]
        for j in range(n):
            if i != j and t[j][i]:
                factor = t[j][i]
                t[j] = [x-factor*y for x,y in zip(t[j],t[i],strict=True)]
    assert all(row[:n] == [int(i==j) for j in range(n)] for i,row in enumerate(t))
    return [row[n:] for row in t]


def dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True)), Q())


def product(a,x):
    return [dot(row,x) for row in a]


def norm(a):
    return max(sum(map(abs,row)) for row in a)


def bracket(x, upper, digits=17):
    assert x > 0
    z = 10**digits
    v = -((-x*z)//1) if upper else (x*z)//1
    return f"{v//z}.{v%z:0{digits}d}"
