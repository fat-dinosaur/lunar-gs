"""Certified horizontal shift for K=Gaussian(0.75)*box(1), A(i+d) convention."""
from fractions import Fraction
from functools import lru_cache
from math import comb, isqrt

import numpy as np

from ._kernel import DTYPE, E, P, Q, smooth_rows, witness

__all__ = ["interval", "slope", "bands", "integrated", "project", "limit_step"]

_FULL = (-0.5, 0.5)
_ONE = 1 << 30   # units for a local time parameter in [0,1]


def _ratio(x):
    if hasattr(x, "as_integer_ratio"):
        a, b = x.as_integer_ratio()
        return Fraction(int(a), int(b))
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    return Fraction(x)


def _inputs(y, z, eps):
    eps = _ratio(eps)
    if eps < 0:
        raise ValueError("negative error budget")
    if not (1 <= len(y) <= 17) or (z is not None and len(z) != len(y)):
        raise ValueError("window length")
    error = 0
    frames = []
    for frame in (y,) if z is None else (y, z):
        values = [_ratio(v) * E - E // 2 for v in frame]
        if any(v < -E or v > E for v in values):
            raise ValueError("input outside fast range")
        rounded = [round(v) for v in values]
        if any(x != r for x, r in zip(values, rounded)):
            error = 1
        frames.append(np.array(rounded, dtype=DTYPE))
    e = -((-eps.numerator * E) // eps.denominator) + error
    if e > E:
        raise ValueError("budget outside fast range")
    return (*frames, e)


def _normalize(b, n):
    if len(b) != n:
        raise ValueError("weight length")
    raw = [_ratio(v) for v in b]
    scale = sum(map(abs, raw))
    if not scale:
        return np.zeros((1, n), dtype=DTYPE), Fraction(0), Fraction(0)
    row = [int(v * P / scale) for v in raw]
    residue = scale * Fraction(P - sum(map(abs, row)), P)
    return np.array([row], dtype=DTYPE), scale, residue


def bands(y, eps, b):
    """Exact rational (t0,t1,lower,upper) per closed cell for sum b_i A'(i+t).

    Only y is used. All b are allowed, including weights computed from data.
    Bounds can be wide. Inputs outside the documented range raise ValueError.
    """
    x, e = _inputs(y, None, eps)
    bank, scale, residue = _normalize(b, len(y))
    a, rho, na, _, c = witness(bank, 1)
    centers = (a @ x).ravel()
    radius = (rho + na * e).ravel()
    l, u = centers - radius, centers + radius
    unit = scale / (P * E)
    pad = unit * Fraction(int(c[0]), 4) + residue * Fraction(9, 16)
    return tuple((Fraction(i, Q) - Fraction(1, 2), Fraction(i + 1, Q) - Fraction(1, 2),
                  unit * int(min(l[i], l[i + 1])) - pad,
                  unit * int(max(u[i], u[i + 1])) + pad) for i in range(Q))


def slope(y, eps, b):
    """Exact rational global bounds for b dot A'(i+t) over the full search interval."""
    cells = bands(y, eps, b)
    return min(r[2] for r in cells), max(r[3] for r in cells)


def _hull(low, high):
    # Outward rounding onto an exactly representable binary lattice.
    grid = Q * _ONE
    return ((low * grid) // 1 / grid, -((-high * grid) // 1) / grid)


def integrated(y, z, eps, b):
    """Use only the y-based derivative bands and one scalar b dot (z-y)."""
    try:
        cells = bands(y, eps, b)
        w = [_ratio(v) for v in b]
        if len(z) != len(w):
            return _FULL
        obs = sum(bi * (_ratio(zi) - _ratio(yi)) for bi, yi, zi in zip(w, y, z))
        margin = 2 * _ratio(eps) * sum(map(abs, w))
        valid = []
        for sign, steps in ((1, cells[Q // 2:]), (-1, cells[:Q // 2][::-1])):
            lower = upper = Fraction(0)
            for k, (_, _, l, u) in enumerate(steps):
                # Traverse outwards. Fit sign*obs in [lower+l*r, upper+u*r].
                lo, hi = Fraction(0), Fraction(1, Q)
                for a, h in ((l, sign*obs + margin - lower),
                             (-u, upper - sign*obs + margin)):
                    if a > 0:
                        hi = min(hi, h/a)
                    elif a < 0:
                        lo = max(lo, h/a)
                    elif h < 0:
                        hi = Fraction(-1)
                if lo <= hi:
                    valid.extend(sign * (Fraction(k, Q) + v) for v in (lo, hi))
                lower += l/Q
                upper += u/Q
        return _hull(min(valid), max(valid)) if valid else _FULL
    except (ArithmeticError, TypeError, ValueError):
        return _FULL


def _bank(n):
    # Unit vectors, shifted binomial averages, and rows fitted to kernel residuals.
    rows = []
    for r in range(min(5, n)):
        mask = [comb(r, j) * (P >> r) for j in range(r + 1)]
        for start in range(n - r):
            rows.append([0] * start + mask + [0] * (n - r - start - 1))
    return np.vstack((np.array(rows, dtype=DTYPE), *smooth_rows(n)))


@lru_cache(maxsize=4)
def _prepared(n):
    bank = _bank(n)
    return bank, witness(bank, 0)


def _cell(g0, g1, curve):
    # Each row requires (1-r)*g0 + r*g1 <= curve*r*(1-r).
    # Integer square root is rounded UP before both endpoints are rounded out.
    left, right = 0, _ONE
    for k in np.flatnonzero((g0 > 0) | (g1 > 0)):
        a, b, c = int(g0[k]), int(g1[k]), int(curve[k])
        if not c:  # only zero b can have zero padded variation
            return None
        v = a - b + c
        delta = v * v - 4 * c * a
        if delta < 0:
            return None
        sq = isqrt(delta)
        sq += sq * sq < delta
        left = max(left, ((v - sq) * _ONE) // (2 * c))
        right = min(right, -(((-v - sq) * _ONE) // (2 * c)))
        if left > right:
            return None
    return left, right


def _enclose(x, z, e, bank, spec, reverse=False):
    a, rho, na, nb, curve = spec
    center = a @ x - bank @ z
    radius = rho + (na + nb) * e
    g = np.column_stack((center - radius, -center - radius))
    if reverse:
        # Swap frames and change sign of d. Domain and box constraints are invariant.
        other = (a @ z - bank @ x)[::-1]
        g = np.column_stack((g, other - radius[::-1], -other - radius[::-1]))
    c = np.tile(curve, 4 if reverse else 2)
    # Endpoint slack c/4 is a cheap rejection, then solve exact necessary
    # quadratics only in cells that might determine an outer endpoint.
    valid = np.flatnonzero((np.minimum(g[:-1], g[1:]) <= c // 4).all(axis=1))
    endpoints = []
    for side, candidates in enumerate((valid, valid[::-1])):
        for j in candidates:
            result = _cell(g[j], g[j + 1], c)
            if result is not None:
                endpoints.append(((int(j) - Q // 2) * _ONE + result[side]) / (Q * _ONE))
                break
        else:
            return _FULL  # contradictory input or budget, no certified decision
    return tuple(endpoints)


def project(y, z, eps, b):
    """Outer hull from a single user projection, using its normalized integer copy."""
    try:
        x, v, e = _inputs(y, z, eps)
        bank, _, _ = _normalize(b, len(x))
        return _enclose(x, v, e, bank, witness(bank, 0))
    except (ArithmeticError, TypeError, ValueError):
        return _FULL


def interval(y, z, eps):
    """Return a dyadic float outer interval for d. Fallback is the full range."""
    try:
        x, v, e = _inputs(y, z, eps)
        return _enclose(x, v, e, *_prepared(len(x)), reverse=True)
    except (ArithmeticError, TypeError, ValueError):
        return _FULL


def limit_step(proposal, bounds):
    """Maximal same-sign part of a proposal that cannot overshoot ANY d in bounds."""
    lo, hi = bounds
    if 0 < lo <= hi <= 0.5 and proposal > 0:
        return min(proposal, lo)
    if -0.5 <= lo <= hi < 0 and proposal < 0:
        return max(proposal, hi)
    return 0.0
