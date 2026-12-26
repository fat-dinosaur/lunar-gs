"""One-dimensional E018 displacement certificates for a Gaussian-box PSF."""
from math import isqrt
import warnings

import numpy as np

from .proof import (Column, D, LIMIT, MASS, MAX_EVAL, MAX_LP, VERSION, inputs,
                    number, require, result, verify)

__all__ = ("interval", "certify", "verify", "project", "safe_step")


def _direction(observed, tick, density):
    """LP heuristic only. The proof does not use its status, primal or objective."""
    from scipy.optimize import linprog, OptimizeWarning
    from scipy.special import ndtr
    m = len(observed)//4
    sites = np.arange(-m, m+1, dtype=float)
    sites = np.r_[sites, sites+tick/D]
    u = (np.arange(-(m+6)*density, (m+6)*density)+.5)/density
    r = abs(sites[:, None]-u)
    k = (ndtr((.5-r)/.75)-ndtr((-.5-r)/.75))/density
    # min t, |K f - observed| <= t, 0 <= f <= 1. The signed row
    # multipliers propose a separator for the *continuous* proof.
    matrix = np.empty((2*len(observed), len(u)+1))
    matrix[:len(observed), :-1], matrix[len(observed):, :-1] = k, -k
    matrix[:, -1] = -1.
    objective = np.zeros(len(u)+1)
    objective[-1] = 1.
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Unrecognized options.*threads", OptimizeWarning)
            fit = linprog(objective, matrix, np.r_[observed, -observed],
                          bounds=[(0., 1.)]*len(u)+[(0., None)], method="highs-ds",
                          options={"threads": 1, "maxiter": 2000})
        multiplier = fit.ineqlin.marginals
        if multiplier is None:
            return None
        n = len(observed)
        c = multiplier[:n]-multiplier[n:]
        norm = np.abs(c).sum()
        if not 0. < norm < np.inf:
            return None
        column = np.rint((MASS-n)*c/norm).astype(np.int64).tolist()
        return column if 0 < sum(map(abs, column)) <= MASS else None
    except (RuntimeError, ValueError, ArithmeticError, AttributeError, TypeError):
        return None


def _walk(plane, x, stop, budget):
    """Prove contiguous pieces starting at x. Failure is never a cut."""
    sign = 1 if x < stop else -1
    nodes = [x]
    while x != stop and len(plane.values)+2 <= budget:
        slack = plane.allowance-plane.support(x)
        if slack <= 0:
            break
        width = abs(x-stop)
        if plane.bend:
            width = min(width, isqrt(slack//plane.bend))
        if not width:
            break
        # Every accepted segment is checked separately. No monotonicity
        # assumption is needed for the binary proposal of a shorter segment.
        k = width
        while k and len(plane.values) < budget:
            if plane.proves(x, x+sign*k):
                x += sign*k
                nodes.append(x)
                break
            k //= 2
        else:
            break
    return nodes


def certify(y, z, eps):
    """JSON-ready proof. No assets. Inputs are samples at i and i+d."""
    v, e = inputs(y, z, eps)
    cuts, segments = [], []
    used = calls = 0
    left, right = -LIMIT, LIMIT
    # A shared constant in [0,1] fits the complete displacement domain.
    constant = max(0, max(v)-e) <= min(1, min(v)+e)
    if not constant:
        # Clipping is used only to make an LP proposal for extreme inputs.
        # The proof uses the exact, unchanged observations v.
        observed = np.array([float(min(2, max(-1, x))) for x in v])
        pending = [0, 1]
        while pending and left < right and calls < MAX_LP and used+2 <= MAX_EVAL:
            side = pending.pop(0)
            x, stop = (left, right) if side == 0 else (right, left)
            for density in (8, 16):
                if calls >= MAX_LP or used+2 > MAX_EVAL:
                    break
                calls += 1
                col = _direction(observed, x, density)
                if col is None:
                    continue
                plane = Column(v, e, col)
                nodes = _walk(plane, x, stop, MAX_EVAL-used)
                used += len(plane.values)
                if len(nodes) <= 1:
                    continue
                if side == 0:
                    left = nodes[-1]
                else:
                    right = nodes[-1]
                    nodes.reverse()
                cuts.append(dict(column=col, ticks=nodes))
                segments.append((nodes[0], nodes[-1]))
                pending.append(side)
                break
    status, hull = result(segments)
    return dict(version=VERSION, status=status, interval=hull, cuts=cuts,
                lp_calls=calls, endpoint_evals=used)


def interval(y, z, eps):
    """Return a safe (lo, hi) hull in grid units, with plus sign in the second view."""
    return tuple(certify(y, z, eps)["interval"])


def _bounds(bounds):
    lo, hi = bounds
    require(-.5 <= number(lo) <= number(hi) <= .5, "invalid hull")
    return float(lo), float(hi)


def project(proposal, bounds):
    """Projection cannot increase the error of a scalar proposal to a feasible d."""
    lo, hi = _bounds(bounds)
    return min(hi, max(lo, float(number(proposal))))


def safe_step(initial, proposal, bounds):
    """Only move from the initial displacement toward the closest hull endpoint."""
    x, p = float(number(initial)), float(number(proposal))
    target = project(x, bounds)
    return min(max(p, min(x, target)), max(x, target))
