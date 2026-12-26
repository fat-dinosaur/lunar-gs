"""Joint fixed-denominator scoring of forward and reverse displacement."""
import math

import numpy as np

from . import METHODS
from ._models import COUNT, STEP, KNOTS, tables

U = np.finfo(float).eps
TIE = 256.*U
# Change of basis of the derivative (power coefficients to Bernstein).
TO_BERN = np.array([[math.comb(j, k)/math.comb(5, k) if k <= j else 0.
                     for j in range(6)] for k in range(6)])


def observations(y, z, eps):
    if any(np.ma.isMaskedArray(a) or np.iscomplexobj(a) for a in (y, z, eps)):
        raise ValueError("expected real unmasked observations and error bound")
    try:
        if np.ndim(eps) != 0 or isinstance(eps, (bool, np.bool_)):
            raise ValueError("eps must be a real scalar")
        eps = float(eps)
        y, z = (np.asarray(a, dtype=float) for a in (y, z))
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid observations or error bound") from exc
    if (y.ndim != 1 or y.shape != z.shape or y.size < 7 or y.size % 2 != 1 or
            not math.isfinite(eps) or eps < 0 or not np.isfinite(y).all()
            or not np.isfinite(z).all()):
        raise ValueError("expected two equal odd windows of length >=7, eps>=0, all finite")
    lower = float(min(y.min(), z.min()))
    upper = float(max(y.max(), z.max()))
    scale = max(1., abs(lower), abs(upper))
    # Compare in scaled units to avoid overflow in an extreme finite input.
    width = upper/scale-lower/scale
    if width <= 2.*(eps/scale)+64.*U or (y.min() == y.max() and z.min() == z.max()):
        return None
    shift = .5*(upper/scale+lower/scale)
    return (y/scale-shift)/width, (z/scale-shift)/width


def curves(y, z, W, D, weights):
    """Cubic vector residuals per method/interval in the unit coordinate t."""
    f = W@y-z[1:-1]
    b = (W@z)[:, ::-1]-y[1:-1]
    dr = np.concatenate([D@y, -(D@z)[:, ::-1]], axis=-1)
    r = np.concatenate([f, b], axis=-1)
    scale = np.tile(np.sqrt(.5*weights), 2)
    r *= scale
    dr *= STEP*scale
    start, end = r[:, :-1], r[:, 1:]
    v, w = dr[:, :-1], dr[:, 1:]
    delta = end-start
    P = np.stack([start, v, 3*delta-2*v-w, v+w-2*delta], axis=2)
    # E(t) = ||sum P_k t^k||^2; construct its derivative in powers of t.
    gram = P@P.swapaxes(-2, -1)
    power = np.stack([2*gram[:, :, 0, 1],
                      2*(gram[:, :, 1, 1]+2*gram[:, :, 0, 2]),
                      6*(gram[:, :, 0, 3]+gram[:, :, 1, 2]),
                      4*(gram[:, :, 2, 2]+2*gram[:, :, 1, 3]),
                      10*gram[:, :, 2, 3], 6*gram[:, :, 3, 3]], axis=-1)
    B = power@TO_BERN
    active = (B.min(axis=-1) < 0.) & (B.max(axis=-1) > 0.)
    return P, power, active, (r*r).sum(axis=-1)


def score(P, s):
    """Energy, first and piecewise second derivative with respect to displacement."""
    j = min(COUNT-1, max(0, int((s+.5)*COUNT)))
    t = (s-KNOTS[j])*COUNT
    a, b, c, d = P[j]
    r = ((d*t+c)*t+b)*t+a
    dr = b+(2*c+3*d*t)*t
    ddr = 2*c+6*d*t
    return (float(r@r), float(2*COUNT*(r@dr)),
            float(2*COUNT**2*(dr@dr+r@ddr)))


def minimum(P, power, active, losses):
    points, values = [KNOTS], [losses]
    for j in np.flatnonzero(active):
        roots = np.roots(power[j, ::-1])
        if not np.isfinite(roots).all():
            raise ArithmeticError("nonfinite root")
        t = roots.real[(np.abs(roots.imag) <= 1.e-8) & (roots.real > 0.) & (roots.real < 1.)]
        if t.size:
            u = t[:, None]
            a, b, c, d = P[j]
            v = ((d*u+c)*u+b)*u+a
            points.append(KNOTS[j]+STEP*t)
            values.append((v*v).sum(axis=1))
    p, e = np.concatenate(points), np.concatenate(values)
    if not np.isfinite(e).all():
        raise ArithmeticError("nonfinite objective")
    chosen = p[e <= e.min()+TIE]
    if np.ptp(chosen) > 1/32:
        return 0., "ambiguous"
    return float(np.clip(chosen.mean(), -.5, .5)), "ok"


def solve(y, z, eps, diagnostics):
    pair = observations(y, z, eps)
    out = {}

    def add(name, s, status, stats=None, zero=None, cond=None):
        if not diagnostics:
            out[name] = float(s)
            return
        value, slope, curvature = stats if stats is not None else (None, None, None)
        out[name] = dict(estimate=float(s), status=status, endpoint=bool(abs(s) == .5),
                         loss=value, zero_loss=zero, slope=slope, curvature=curvature,
                         condition=cond if cond is not None and math.isfinite(cond) else None)

    if pair is None:
        for name in METHODS:
            add(name, 0., "flat")
        return out
    y, z = pair
    W, D, wt, cond, failed = tables(len(y))
    g = .25*(y[2:]-y[:-2]+z[2:]-z[:-2])
    diff = z[1:-1]-y[1:-1]
    den, num = float(wt@(g*g)), float(wt@(diff*g))
    weak = den <= TIE
    s = 0. if weak else float(np.clip(num/den, -.5, .5))
    stats = (float(wt@(s*g-diff)**2), 2*(den*s-num), 2*den)
    add("direct", s, "weak_gradient" if weak else "ok", stats, float(wt@(diff*diff)))

    P, power, active, grid = curves(y, z, W, D, wt)
    for j, name in enumerate(METHODS[1:]):
        if name in failed:
            add(name, 0., "collocation_failed")
            continue
        try:
            s, status = minimum(P[j], power[j], active[j], grid[j])
            stats = score(P[j], s) if diagnostics else None
            add(name, s, status, stats, float(grid[j, COUNT//2]), cond.get(name))
        except (np.linalg.LinAlgError, ArithmeticError):
            add(name, 0., "numerical_failure")
    return out
