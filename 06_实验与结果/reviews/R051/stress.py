"""Construct analytic stress scenes from a sign partition of the selected residual."""
from fractions import Fraction as F
from functools import lru_cache
import math

import mpmath as mp
import numpy as np

from rational import check


def real(x):
    return mp.mpf(x.numerator)/x.denominator


def sign_partition(a, b, t, p):
    """Midpoint sign samples only pick a scene. No quadrature is used to score it."""
    s = .75
    rt = math.sqrt(2)*s
    c = 1/(math.sqrt(2*math.pi)*s)

    @lru_cache(None)
    def ker(x, order):
        if not order:
            u = abs(x)
            return .5*(math.erfc((u-.5)/rt)-math.erfc((u+.5)/rt))
        return c*(math.exp(-.5*((x+.5)/s)**2)-math.exp(-.5*((x-.5)/s)**2))

    q = 256
    start = -8
    end = len(b)+7
    cuts = []
    last = 0
    for j in range(start*q, end*q):
        u = (j+.5)/q
        r = math.fsum(w*ker(i+t-u, p)-v*ker(i-u, 0)
                      for i, (w, v) in enumerate(zip(b, a, strict=True)))
        sign = 1 if r >= 0 else -1
        if sign != last:
            cuts.append((j/q, sign-last))
            last = sign
    cuts.append((end, -last))
    return cuts


def one(pm, order, pattern, j):
    k = pm._kernel
    b = [v*k.P//sum(map(abs, pattern)) for v in pattern]
    check(sum(map(abs, b)) == k.P, "test row")
    a, radius, *_ = k.witness(np.array([b], np.int64), order)
    a = a[j, 0].tolist()
    bound = mp.mpf(int(radius[j, 0]))/(k.P*k.E)
    t = (j-16)/32
    cuts = sign_partition(a, b, t, order)
    # h0 is zero beyond [-8,n-1+8] and +/-1/2 on each sign run.
    # A = 1/2 + (Gaussian(sqrt(.75^2+tau^2))*box)*h0 for f = 1/2 + Gaussian(tau)*h0.
    tau = mp.mpf(1)/256
    var = mp.mpf(9)/16+tau**2
    norm = 1/mp.sqrt(2*mp.pi*var)

    @lru_cache(None)
    def cdf(x):
        return mp.erfc(-x/mp.sqrt(2*var))/2

    def primitive(x):
        return x*cdf(x)+var*norm*mp.exp(-x*x/(2*var))

    def reading(x, deriv=0):
        fun = cdf if deriv else primitive
        result = mp.fsum(jump*(fun(x-u+.5)-fun(x-u-.5)) for u, jump in cuts)/2
        return result if deriv else result+mp.mpf(".5")

    n = len(b)
    first = [reading(i) for i in range(n)]
    second = [reading(i+t) for i in range(n)]
    target = [reading(i+t, order) for i in range(n)]
    exact = mp.fsum(v*(x-(0 if order else mp.mpf(".5"))) for v, x in zip(b, target))/k.P
    error = exact-mp.fsum(w*(y-mp.mpf(".5")) for w, y in zip(a, first))/k.P
    check(0 <= error <= bound, "residual outside integer witness")

    def quant(data, weights, sign):
        return [F(int(mp.nint(u*2**60)), 2**60)+F(sign*(int(w > 0)-int(w < 0)), 100001)
                for u, w in zip(data, weights, strict=True)]

    y, z = quant(first, a, -1), quant(second, b, 1)
    eps = F(1, 100000)
    w = [F(v, k.P) for v in b]
    for fun, args in ((pm.interval, ()), (pm.project, (w,)), (pm.integrated, (w,))):
        lo, hi = fun(y, z, eps, *args)
        check(lo <= t <= hi, "sign stress truth")
    if order:
        for x0, x1, lo, hi in pm.bands(y, eps, w):
            if x0 <= t <= x1:
                check(real(lo) <= exact <= real(hi), "adjacent derivative cells")
    return dict(order=order, kernel_offset=t, constant_runs=len(cuts)-1, b_pattern=pattern,
                residual=float(error), allowance=float(bound), ratio=float(error/bound))


def adversary(pm):
    single = [0]*4+[1]+[0]*4
    avg = [math.comb(8, j) for j in range(9)]
    signed = [1, -1, 1, -1, 0, 1, -1, 1, -1]
    return [one(pm, p, b, j) for p in (0, 1) for b, j in ((single, 31), (avg, 23), (signed, 5))]
