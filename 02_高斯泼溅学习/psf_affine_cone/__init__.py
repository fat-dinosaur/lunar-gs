"""E021 A. Certified d hull for z_i = g A(i+d) + b + e'_i; no clipping."""
from fractions import Fraction
from math import isqrt

import numpy as np

from ._kernel import DTYPE, E, Q, witnesses

__all__ = ["interval", "comparisons", "limit_step"]
FULL = (-0.5, 0.5)
SUB = 1 << 12
GRID = 1 << 19
FAIL = (TypeError, ValueError, ArithmeticError)


def _ratio(v):
    if isinstance(v, (int, np.integer)):
        return Fraction(int(v))
    if hasattr(v, "as_integer_ratio"):
        n, d = v.as_integer_ratio()
        return Fraction(int(n), int(d))
    return Fraction(v)


def _read(y, z, eps):
    eps = _ratio(eps)
    if len(y) not in (9, 17) or len(y) != len(z) or not 0 <= eps <= Fraction(1, 8):
        raise ValueError("window length or error budget")

    def convert(frame):
        values = [(_ratio(v)*E - E//2) for v in frame]
        if any(abs(v) > E for v in values):
            raise ValueError("sample outside supported range")
        return np.array([round(v) for v in values], dtype=DTYPE)

    return convert(y), convert(z), -((-eps.numerator*E)//eps.denominator)+1


def _baseline(yc, zc, ry, rz, nz, curve):
    """Use only |z-A| <= eps+3/8. Exact quadratic tests with outward roots."""
    dev = yc-zc
    radius = ry + rz + nz*(3*E//8)
    gap = np.column_stack((dev-radius, -dev-radius))
    c = np.tile(curve, 2)
    valid = np.flatnonzero((np.minimum(gap[:-1], gap[1:]) <= c//4).all(axis=1))
    hull = []
    for right in (False, True):
        for j in valid[::-1] if right else valid:
            l, h = 0, SUB
            for k in np.flatnonzero((gap[j] > 0) | (gap[j+1] > 0)):
                a, b, q = int(gap[j, k]), int(gap[j+1, k]), int(c[k])
                if not q:
                    continue
                v = a-b+q
                delta = v*v-4*q*a
                if delta < 0:
                    l, h = 1, 0
                    break
                r = isqrt(delta)
                r += r*r < delta
                l = max(l, (v-r)*SUB//(2*q))
                h = min(h, -((-v-r)*SUB//(2*q)))
                if h < l:
                    break
            if l <= h:
                hull.append(((int(j)-Q//2)*SUB + (h if right else l))/(Q*SUB))
                break
        else:
            return FULL
    return tuple(hull)


def _setup(y, z, eps):
    x, v, e = _read(y, z, eps)
    a, w, rho, ny, nz, mass, curve = witnesses(len(x))
    yc, zc = a @ x, w @ v
    ry, rz = rho + ny*e, nz*e
    loose = _baseline(yc, zc, ry, rz, nz, curve)
    # At the two endpoints of u=(12+8*lambda)/15, bound 15*E*c.
    # c=(u-1)/2-u*b. The mass on the z side need not be one or time invariant.
    strips = np.empty((Q+1, 4, mass.shape[1]+1), dtype=DTYPE)
    for k, t in enumerate((12, 20)):
        center = 15*yc-t*zc
        radius = 15*ry+t*rz
        strips[:, k, :-1] = (center-radius)//mass
        strips[:, k+2, :-1] = -((-(center+radius))//mass)
    # Last column encodes the physical intercept bounds for |b|<=1/8.
    strips[:, :, -1] = (-3*E, 0, 0, 5*E)
    s = np.minimum(mass[:-1], mass[1:])
    curv = -((-15*curve)//s)
    return loose, (strips, mass, np.pad(curv, ((0, 0), (0, 1))))


def _coarse(spec):
    strips, _, curv = spec
    pad = (curv+3)//4
    cells = np.empty_like(strips[:-1])
    cells[:, :2] = np.minimum(strips[:-1, :2], strips[1:, :2])-pad[:, None]
    cells[:, 2:] = np.maximum(strips[:-1, 2:], strips[1:, 2:])+pad[:, None]
    return cells


def _part(spec, j, k, right):
    """Enclose 0..k/SUB, or k/SUB..1. No grid-only exclusion."""
    strips, mass, curv = spec
    v0, v1 = strips[j], strips[j+1]
    p = k*mass[j+1]
    theta = (GRID*p)//((SUB-k)*mass[j]+p)
    # Interpolate with mass-adjusted coordinates. The unknown fraction
    # after flooring theta costs at most one unit of slope.
    start = v0[:, :-1]
    delta = v1[:, :-1] - start
    base = v1 if right else v0
    mixed = delta*theta
    low = start[:2]+(mixed[:2]+np.minimum(delta[:2], 0))//GRID
    high = start[2:]+(mixed[2:]+np.maximum(delta[2:], 0)+GRID-1)//GRID
    peak = max(k, SUB//2) if right else min(k, SUB//2)
    pad = -((-curv[j, :-1]*(peak*(SUB-peak)))//(SUB*SUB))
    out = base.copy()
    out[:2, :-1] = np.minimum(base[:2, :-1], low)-pad
    out[2:, :-1] = np.maximum(base[2:, :-1], high)+pad
    return out


def _difference(cell):
    """Test each L_i-U_j <= 0 with its own gain, no constraint on b."""
    l0, l1, h0, h1 = cell[:, :-1]
    # A pair fails iff both endpoint differences are strictly positive.
    order = np.argsort(h0)
    k = np.searchsorted(h0[order], l0, side="left")
    cumulative = np.minimum.accumulate(h1[order])
    return not np.any((k > 0) & (l1 > cumulative[k-1]))


def _closure(cell, trace=None):
    """Outer interval for the ONE gain coordinate, or None after a strict cut."""
    l0, l1, h0, h1 = cell
    lo, hi = 0, GRID
    for _ in range(16):
        k = (lo+hi)//2
        low = (GRID-k)*l0 + k*l1
        high = (GRID-k)*h0 + k*h1
        i, j = low.argmax(), high.argmin()
        if low[i] <= high[j]:
            break
        a, b = int(l0[i])-int(h0[j]), int(l1[i])-int(h1[j])
        if trace is not None:
            trace.append((int(i), int(j), lo, hi, a, b))
        if min((GRID-lo)*a+lo*b, (GRID-hi)*a+hi*b) > 0:
            return None
        # Python integer arithmetic. Round the root toward the discarded side.
        if a > b:
            new = a*GRID//(a-b)
            if new <= lo:
                break
            lo = new
        else:
            new = -((a*GRID)//(b-a))
            if new >= hi:
                break
            hi = new
    return lo, hi


def _joint(cell):
    return _closure(cell) is not None


def _hull(spec, check):
    cells = _coarse(spec)
    # Independent of gain. Omit the offset prior for the difference ablation.
    body = cells[:, :, :-1] if check is _difference else cells
    possible = np.flatnonzero(np.minimum(body[:, 0], body[:, 1]).max(axis=1)
                              <= np.maximum(body[:, 2], body[:, 3]).min(axis=1))
    ends = []
    for right in (False, True):
        for j in possible[::-1] if right else possible:
            if check(cells[j]):
                break
        else:
            return FULL
        a, b = 0, SUB
        while b-a > 1:
            mid = (a+b)//2
            if check(_part(spec, j, mid, right)) == right:
                a = mid
            else:
                b = mid
        ends.append(((int(j)-Q//2)*SUB+(b if right else a))/(Q*SUB))
    return tuple(ends) if ends[0] <= ends[1] else FULL


def _intersection(first, second):
    lo, hi = max(first[0], second[0]), min(first[1], second[1])
    return (lo, hi) if lo <= hi else FULL


def interval(y, z, eps):
    """Closed float hull in pixels. No cross-window state, assumed g or clipping."""
    try:
        loose, spec = _setup(y, z, eps)
        return _intersection(loose, _hull(spec, _joint))
    except FAIL:
        return FULL


def comparisons(y, z, eps):
    """Global inflation, offset-free pairwise constraints, shared calibration."""
    try:
        loose, spec = _setup(y, z, eps)
        return (loose, _intersection(loose, _hull(spec, _difference)),
                _intersection(loose, _hull(spec, _joint)))
    except FAIL:
        return FULL, FULL, FULL


def limit_step(proposal, bounds):
    """Only the same-sign prefix safe for every shift in the hull."""
    l, h = bounds
    if 0 < l <= h <= .5 and proposal > 0:
        return min(proposal, l)
    if -.5 <= l <= h < 0 and proposal < 0:
        return max(proposal, h)
    return 0.0
