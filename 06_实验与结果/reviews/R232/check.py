"""R232. Check against explicit ordered composites and their exact local derivatives."""

import json
from fractions import Fraction
from itertools import permutations
from math import exp, factorial, pi, sqrt
from statistics import NormalDist

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from moments import LO, HI, analytic_bound, evaluate


def ordered(order, alpha, color, bg):
    # Back to front. Each layer gets its own suffix and then a prefix scale.
    x, n = bg, len(order)
    da, dc = [0] * n, [0] * n
    for i in reversed(order):
        da[i], dc[i] = color[i] - x, alpha[i]
        x += alpha[i] * da[i]
    t = 1
    for i in order:
        da[i] *= t
        dc[i] *= t
        t *= 1 - alpha[i]
    return x, da + dc


def normal_order(order, mu, sigma):
    """Ordering probability and d/dmu from the two endpoint boundaries."""
    i, j = order[:2]
    n = len(order)
    grad = np.zeros(n)

    def boundary(a, b, other=None):
        sa, sb = sigma[a]**2, sigma[b]**2
        v = sa + sb
        rate = exp(-0.5 * (mu[a] - mu[b])**2 / v) / sqrt(2 * pi * v)
        if other is None:
            return rate
        mid = (sb * mu[a] + sa * mu[b]) / v
        z = (mu[other] - mid) / sqrt(sigma[other]**2 + sa * sb / v)
        return rate * ndtr(z if a == i else -z)

    if n == 2:
        prob = ndtr((mu[j] - mu[i]) / sqrt(sigma[i]**2 + sigma[j]**2))
        grad[j] = boundary(i, j)
        grad[i] = -grad[j]
    else:
        k = order[2]

        def integrand(z):
            t = mu[j] + sigma[j] * z
            return (exp(-0.5 * z**2) / sqrt(2 * pi)
                    * ndtr((t - mu[i]) / sigma[i]) * ndtr((mu[k] - t) / sigma[k]))

        prob = quad(integrand, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13)[0]
        grad[i] = -boundary(i, j, k)
        grad[k] = boundary(j, k, i)
        grad[j] = -grad[i] - grad[k]
    return prob, grad


def enumerate_orders(alpha, color, bg, y, mu, sigma):
    n = len(alpha)
    if mu is None:
        alpha, color = [[Fraction(str(x)) for x in group] for group in (alpha, color)]
        bg, y = Fraction(str(bg)), Fraction(str(y))
    m, risk, mass = 0, 0, 0
    dm, dr = ([0] * (n * (2 if mu is None else 3)) for _ in range(2))
    for order in permutations(range(n)):
        p, dp = ((Fraction(1, factorial(n)), []) if mu is None
                 else normal_order(order, mu, sigma))
        x, dx = ordered(order, alpha, color, bg)
        mass += p
        m += p * x
        risk += p * (x - y)**2
        for j, g in enumerate(dx):
            dm[j] += p * g
            dr[j] += 2 * p * (x - y) * g
        for j, g in enumerate(dp, 2 * n):
            dm[j] += g * x
            dr[j] += g * (x - y)**2
    if abs(mass - 1) > 1e-13:
        raise ArithmeticError(mass)
    return np.array([[m, *dm], [(m - y)**2, *(2 * (m - y) * g for g in dm)],
                     [risk, *dr]], dtype=float)


def cases():
    a = [0.8, 0.3, 1.0, 0.0, 0.65, 0.9]
    c = [0.2, 0.95, 0.45, 0.7, 0.1, 1.0]
    for n in range(1, 7):
        yield f"uniform_{n}", (a[:n], c[:n], 0.1, 0.61, None, None)
    yield "middle", ([0.5] * 3, [0, 1, 0], 0, 0.25, None, None)
    for z in (-5, 0, NormalDist().inv_cdf(0.75), 5):
        yield f"normal_gap_{z:g}", ([0.8, 0.8], [1, 0], 0, 0.56,
                                    [20, 20 + z], [sqrt(0.5)] * 2)
    yield "normal_3", ([1, 0.35, 0.8], c[:3], 0.1, 0.61,
                       [20, 19.65, 20.5], [0.65, 0.85, 1.15])


def check():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {}
    for name, args in cases():
        n, mu, sigma = len(args[0]), *args[-2:]
        ref = enumerate_orders(*args)
        ks = [(n + 1) // 2] if mu is None else [32, 64, 128, 256]
        err = {}
        for k in ks:
            diff = np.abs(evaluate(*args, k) - ref)
            err[k] = [float(diff[:, j:i].max()) for j, i in
                      [(0, 1), *[(j, j + n) for j in range(1, diff.shape[1], n)]]]
        report[name] = row = {"reference": ref.tolist(), "max_abs": err}
        if mu is not None:
            if min(min(u - LO, HI - u) / s for u, s in zip(mu, sigma)) < 14:
                raise ArithmeticError("insufficient tail margin")
            row["analytic_bound_256"] = analytic_bound(n, 256, min(sigma))
        row["pass"] = bool(np.isfinite(diff).all() and diff.max() <= 1e-10)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(r["pass"] for r in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    check()
