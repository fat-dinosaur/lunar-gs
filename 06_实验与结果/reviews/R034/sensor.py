"""有限像元的解析内积分与外层 Romberg。全部长度使用协议单位。"""
from functools import lru_cache
from math import fsum, hypot
from struct import pack, unpack


def f32(x):
    return unpack("f", pack("f", x))[0]


def b(y):
    return .5 + y * (1.5 - 2 * y * y)


def moment_coefficients():
    # y b'(y) b(y)^n 的不定积分，各项常数取 0
    p = [0., 1.5, 0., -6.]
    for _ in range(11):
        yield [a / (i+1) for i, a in enumerate(p)]
        pp = [0.] * (len(p)+3)
        for i, a in enumerate(p):
            pp[i] += .5*a
            pp[i+1] += 1.5*a
            pp[i+3] -= 2*a
        p = pp


COEFS = tuple(moment_coefficients())


def primitive(y, coeff):
    v = 0.
    for a in reversed(coeff):
        v = y*(a+v)
    return v


def strip(p, s, m, w, x_color):
    r = hypot(1., s)
    ell = 30*r - s*p/r
    if w == 0:
        mean, rate = .5, 0.
    else:
        def boundary(q):
            y = 30*q/ell
            for _ in range(4):
                y -= (ell*y + q*(m*b(y)-30))/(ell + q*m*(1.5-6*y*y))
            assert abs(y) < .404 and abs(y - q*(30-m*b(y))/ell) < 2e-15
            return y

        lo, hi = boundary(-w), boundary(w)
        moments = [primitive(hi, c)-primitive(lo, c) for c in COEFS]
        ratio = m/30
        scale = ell/(60*w)
        mean = .5*(b(lo)+b(hi)) - scale*fsum(a*ratio**n for n, a in enumerate(moments))
        rate = -scale/30*fsum(n*a*ratio**(n-1) for n, a in enumerate(moments[1:], 1))
    if x_color:
        skew = (p/r + s*30*r)/ell
        return (.5 + .03*(p*r*30/ell - skew*m*mean), -.03*skew*(mean+m*rate))
    return .2+.7*mean, .7*rate


@lru_cache(None)
def sensor(s, delta, w=.5, x_color=False, order=4):
    point = lambda p: strip(p, s, .37+delta, w, x_color)
    prev = [tuple((a+b)/2 for a, b in zip(point(-.5), point(.5)))]
    for k in range(1, order+1):
        n = 2**k
        mids = [point(i/n-.5) for i in range(1, n, 2)]
        curr = [tuple(a/2+fsum(t[j] for t in mids)/n for j, a in enumerate(prev[0]))]
        for t in range(k):
            curr.append(tuple(a+(a-b)/(4**(t+1)-1) for a, b in zip(curr[t], prev[t])))
        prev = curr
    return prev[-1]
