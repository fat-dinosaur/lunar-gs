"""固定门槛的一维积分。只在生成或重演时依赖 SciPy。"""
from __future__ import annotations

from functools import lru_cache
from math import acos, atan2, cos, exp, expm1, inf, log, pi, sqrt
import warnings

from scipy.integrate import quad, IntegrationWarning
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr, ndtri, ndtri_exp

from schema import CASES, CUTS, Z95, K_GRID, FAMILIES

ROOT2PI = sqrt(2*pi)
FIXED = (-.5, 0., Z95)


def integrate(f, lo, hi, knots=()):
    if hi <= lo:
        return 0.
    points = sorted(set(x for x in knots if lo < x < hi))
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        value, _ = quad(f, lo, hi, points=points, limit=240,
                        epsabs=2e-13, epsrel=2e-12)
    return value


def pair(c, rho, alt=False, angle=None):
    """最大值右尾。第二路用标准正态条件分布，近退化按条件标准差切段。"""
    q = float(ndtr(-c))
    if rho == -1:
        return min(1., 2*q)
    if rho == 1 and angle is None:
        return q
    if not alt:
        theta = angle if angle is not None else acos(rho)
        return q + integrate(lambda x: exp(-.5*(c/cos(x))**2), 0, theta/2)/pi
    if rho == 1:
        return q
    sd = sqrt((1-rho)*(1+rho))
    knots = [(c+j*sd)/rho for j in (-10, -4, -1, 0, 1, 4, 10)] if rho else ()
    return q + integrate(lambda x: exp(-.5*x*x)*ndtr((rho*x-c)/sd)/ROOT2PI,
                         -11., c, knots)


def maximum(s, log_m):
    """s=log X，X~Exp(1)。不构造 m、exp(log_m) 或 1−极小尾。"""
    d = s-log_m
    if d < -36:
        # log(1-exp(-exp(d))) = d + O(exp(d)).
        return -float(ndtri_exp(d))
    if d <= 0:
        return -float(ndtri_exp(log(-expm1(-exp(d)))))
    return float(ndtri_exp(-exp(d)))


def max_tail(x, log_m):
    """给定公共正态量后的独立最大值尾。"""
    if x > 8:
        log_neg_log = log_ndtr(-x)
    else:
        log_neg_log = log(-log_ndtr(x))
    y = log_m+log_neg_log
    return 1. if y > 4 else -expm1(-exp(y))


def exp_integral(log_m, func):
    return integrate(lambda s: exp(s-exp(s))*func(maximum(s, log_m)),
                     -40., 4., (-20., -8., -4., -1., 0., 1., 2., 3.))


@lru_cache(None)
def max_mean(log_m):
    return exp_integral(log_m, lambda x: x)


def mixture(c, log_m, lam, alt=False):
    """sqrt(lam)*max_i(g_i)+sqrt(1-lam)*G。"""
    a, b = sqrt(lam), sqrt(1-lam)
    if a == 0:
        return float(ndtr(-c))
    if b == 0:
        return max_tail(c, log_m)
    if not alt:
        return exp_integral(log_m, lambda x: ndtr((a*x-c)/b))
    # 自变量为公共正态量。按条件最大值的幂指数分割陡变段。
    knots = [(c-a*maximum(z, log_m))/b for z in (-38, -16, -8, -3, 0, 2, 4)]
    return integrate(lambda x: exp(-.5*x*x)*max_tail((c-b*x)/a, log_m)/ROOT2PI,
                     -10., 10., knots)


def probabilities(i, c, alt=False):
    if i == 12:
        return float(ndtr(-c)), mixture(c, log(16), .75, alt)
    if i in (13, 14):
        m = 16 if i == 13 else 64
        lam = .5/log(16) if i == 13 else .1
        full = 1-float(ndtr(c))**m if alt else max_tail(c, log(m))
        return mixture(c, log(m), lam, alt), full
    # 按计划单独填写解析相关，避免用模拟程序生成的矩阵给自己定标。
    rp, rf = {
        1: (48/65, 48/65), 2: (48/65, 12/65), 3: (48/65, -24/65),
        4: (1., -.28), 5: (1., 0.), 6: (0., 0.),
        7: (0., 0.), 8: (0., 0.), 9: (0., 0.), 10: (0., 0.),
        11: (48/65, 12/65), 15: (1., 1.), 16: (-1., -1.),
    }[i]
    return pair(c, rp, alt), pair(c, rf, alt)


def finite():
    for i in range(1, len(CASES)+1):
        m = {12: 16, 13: 16, 14: 64}.get(i, 2)
        quantiles = [brentq(lambda c: probabilities(i, c)[j]-.05, 1., 5.,
                             xtol=1e-13) for j in (0, 1)]
        for cut, c in zip(CUTS, (*FIXED, *quantiles, -float(ndtri(.05/m))), strict=True):
            yield i, cut, c, *probabilities(i, c), *probabilities(i, c, True)


def bounds(c, L, lam):
    l = sqrt(2*(L-log(L)))
    u = sqrt(2*(L+log(L)))
    a, b = sqrt(lam), sqrt(1-lam)
    low = ndtr((a*l-c)/b)*(-expm1(-L*l/(ROOT2PI*(1+l*l))))
    high = ndtr((a*u-c)/b)+ndtr((c-a*u)/b)/(ROOT2PI*L*u)
    return float(low), float(high)


def limits():
    for k in K_GRID:
        L = k*log(2)
        for family in FAMILIES:
            for cut, c in zip(CUTS[:3], FIXED, strict=True):
                if family in ("same", "aligned"):
                    # lambda 列表示第一种长度的平方，第二种长度为 .5+span。
                    span = 1/L if family == "aligned" else 0.
                    x, y = .5, .5+span
                    u, v = sqrt(1-x*x), sqrt(1-y*y)
                    rho = x*y+u*v if span else 1.
                    theta = atan2(y*u-x*v, rho)
                    yield (k, L, family, cut, .25, span/ROOT2PI,
                           pair(c, rho, angle=theta), pair(c, rho, True),
                           float(ndtr(-c)), None, None)
                else:
                    lam, shift = {"vanish": (L**-2, 0.), "constant": (.5/L, 1.),
                                  "diverge": (L**-.5, inf)}[family]
                    yield (k, L, family, cut, lam, sqrt(lam)*max_mean(L),
                           mixture(c, L, lam), mixture(c, L, lam, True),
                           float(ndtr(shift-c)), *bounds(c, L, lam))
