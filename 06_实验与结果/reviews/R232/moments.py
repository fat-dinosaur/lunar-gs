"""R232. Scalar pixels, no clipping. All inputs and nodes are CPU float64."""

from math import exp, pi, sqrt

import numpy as np
import torch


LO, HI = 3.0, 37.0  # m, fixed even when differentiating the means


def _measure(t, means, widths):
    """Return density and survival. No normal parameters means iid U(0,1)."""
    if means is None:
        return torch.ones_like(t), 1 - t
    z = (t - means) / widths
    return (-0.5 * z.square()).exp() / (widths * sqrt(2 * pi)), torch.erfc(z / sqrt(2)) / 2


def moments(a, c, bg, target, means, widths, k):
    """Mean pixel, square of mean residual, mean square residual."""
    nodes, weights = np.polynomial.legendre.leggauss(k)
    x, w = (torch.tensor(vec, device="cpu") / 2 for vec in (nodes + 1, weights))
    lo, hi = (0.0, 1.0) if means is None else (LO, HI)
    u = lo + (hi - lo) * x
    v = u[:, None] + (hi - u[:, None]) * x[None, :]
    wu = (hi - lo) * w
    wuv = (wu * (hi - u))[:, None] * w[None, :]

    # Coefficients selecting one marked layer for the mean and diagonal.
    P = D = 1
    M = S = 0
    # Coefficients of 1, X, Y, XY in a product with X^2 = Y^2 = 0.
    H = 1
    L = R = C = 0
    for i, alpha in enumerate(a):
        mu = None if means is None else means[i]
        sigma = None if widths is None else widths[i]
        f, g = _measure(u, mu, sigma)
        fv, gv = _measure(v, mu, sigma)
        q, d = 1 - alpha, alpha * (c[i] - bg)
        p, s = q + alpha * g, q**2 + alpha * (1 + q) * g
        P, M = P * p, M * p + P * d * f
        D, S = D * s, S * s + D * d**2 * f
        h = q**2 + alpha * (gv + q * g[:, None])
        left, right = (d * q * f)[:, None], d * fv
        H, L, R, C = H * h, L * h + H * left, R * h + H * right, C * h + L * right + R * left

    m = (wu * M).sum()
    second = (wu * S).sum() + 2 * (wuv * C).sum()
    r = bg - target
    return bg + m, (r + m)**2, r**2 + 2 * r * m + second


def evaluate(alpha, color, bg, target, means, widths, k):
    def cpu(x):
        return torch.tensor(x, device="cpu", dtype=torch.float64)

    params = [cpu(alpha).requires_grad_(), cpu(color).requires_grad_()]
    mu = sigma = None
    if means is not None:
        mu, sigma = cpu(means).requires_grad_(), cpu(widths)
        params.append(mu)
    vals = moments(*params[:2], bg, target, mu, sigma, k)
    rows = []
    for idx, val in enumerate(vals):
        grads = torch.autograd.grad(val, params, retain_graph=idx < 2)
        rows.append([val.item(), *torch.cat(grads).tolist()])
    return np.array(rows)


def analytic_bound(n, k, min_width, rho=1.25):
    """Upper bounds on quadrature + tail only. See ERROR.md for hypotheses."""
    span = HI - LO
    s = min_width
    h = span * (rho - 1 / rho) / 4
    g = exp((h / s)**2 / 2) / (s * sqrt(2 * pi))
    a = 1 + 2 * h * g
    gamma = max(2, (h / s + exp(-0.5)) / s, 2 * g / a)
    jac = (2 + rho + 1 / rho) / 4
    p = 2 * exp(-14**2 / 2) / (14 * sqrt(2 * pi))

    def term(d):
        m = (span * g)**d * jac**(d - 1) * a**(n - d)
        return (max(2 * d * p, sqrt(d * p) / s)
                + 4 * d * m * gamma * rho**(-2 * k) / (1 - 1 / rho))

    mean = n * term(1)
    risk = 3 * mean + 2 * n * (n - 1) * term(2)
    return mean, 2 * mean * (1 + max(1, 1 / (s * sqrt(2 * pi))) + mean), risk
