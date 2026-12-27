"""标准库独立数值参照，不调用生成器、SciPy 或随机数。"""
from __future__ import annotations

from functools import lru_cache
from math import acos, atan2, cos, erfc, exp, fsum, log, log1p, pi, sqrt


def sf(x):
    return .5*erfc(x/sqrt(2))


def arc(c, theta):
    if theta == pi:
        return min(1., 2*sf(c))
    if c == 0:
        return .5+theta/(2*pi)
    # 中点网格，Richardson 消去二阶项。
    def approx(n):
        h = theta/(2*n)
        return h/pi*fsum(exp(-.5*(c/cos(h*(j+.5)))**2) for j in range(n))

    return sf(c)+(4*approx(256)-approx(128))/3


def normal_max(c, rho):
    return arc(c, acos(rho))


@lru_cache(None)
def density(log_m):
    """最大值密度 m φ(x) Φ(x)^(m−1) 的平移与尺度变换。"""
    t = sqrt(2*log_m)
    offset = .5*log(4*pi*log_m)
    factor = 1-exp(-log_m)
    n = 4096
    step = 50/n
    nodes = []
    for j in range(n+1):
        v = -10+j*step
        d = (v-offset)/t
        x = t+d
        first = -v-.5*d*d  # log(m φ(x)/t)，不减两个大数
        if x < 20:
            core = exp(log_m)*(-log1p(-sf(x)))
        else:
            # Q(x)/φ(x) = (1−1/x²+3/x⁴−...)/x，截到 x^(-16)。
            ratio = term = 1.
            for k in range(1, 9):
                term *= -(2*k-1)/(x*x)
                ratio += term
            core = exp(first)*t*ratio/x  # Q(x) 与 −log(1−Q(x)) 在此精度相同
        weight = 1 if j in (0, n) else 2+2*(j % 2)
        nodes.append((x, exp(first-core*factor)*step*weight/3))
    if abs(fsum(w for _, w in nodes)-1) > 2e-10:
        raise ValueError(f"maximum density lost mass at log_m={log_m}")
    return nodes


def orth(c, L, lam):
    a, b = sqrt(lam), sqrt(1-lam)
    grid = density(L)
    return (fsum(w*sf((c-a*x)/b) for x, w in grid),
            a*fsum(w*x for x, w in grid))


def finite_ref(i, c):
    if i == 12:
        return sf(c), orth(c, log(16), .75)[0]
    if i in (13, 14):
        m = 16 if i == 13 else 64
        lam = .5/log(16) if i == 13 else .1
        return orth(c, log(m), lam)[0], 1-sf(-c)**m
    if i in (1, 2, 3, 11):
        vis = (4/5)*(3/13)
        residual = (3/5)*(12/13)
        orientation = {1: 1, 2: 0, 3: -1, 11: 0}[i]
        return normal_max(c, vis+residual), normal_max(c, vis+orientation*residual)
    if i == 4:
        return sf(c), normal_max(c, .6**2-.8**2)
    if i == 15:
        return sf(c), sf(c)
    if i == 16:
        return (min(1., 2*sf(c)),)*2
    if 5 <= i <= 10:
        return (sf(c) if i == 5 else 1-sf(-c)**2), 1-sf(-c)**2
    raise ValueError(i)


def limit_ref(k, family, c):
    L = k*log(2)
    if family in ("same", "aligned"):
        d = (1/L if family == "aligned" else 0.)
        x = .5+d
        theta = pi/3-atan2(sqrt(1-x*x), x)
        p = arc(c, max(0., theta))
        return .25, d/sqrt(2*pi), p, sf(c), None, None
    lam = {"vanish": 1/L**2, "constant": 1/(2*L), "diverge": 1/sqrt(L)}[family]
    target = {"vanish": sf(c), "constant": sf(c-1), "diverge": 1.}[family]
    p, width = orth(c, L, lam)
    lo, hi = (sqrt(2*(L+sign*log(L))) for sign in (-1, 1))
    def H(t):
        return sf((c-t*sqrt(lam))/sqrt(1-lam))
    left = H(lo)*(1-exp(-L/(sqrt(2*pi)*(lo+1/lo))))
    right = H(hi)+(1-H(hi))/(sqrt(2*pi)*L*hi)
    return lam, width, p, target, left, right
