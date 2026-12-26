"""E021 B route. No cross-window access. Only the proof decides which segments go."""
from functools import lru_cache
from warnings import catch_warnings, filterwarnings

import numpy as np

from psf_displacement import _walk, project, safe_step
from psf_displacement.proof import kernel
from .proof import (CAP, D, DIFF, FULL, INFLATE, LIMIT, MASS, MAX_EVAL, S,
                    observations, report, separator, verify)

__all__ = ("interval", "certify", "verify", "project", "safe_step")


@lru_cache(maxsize=8)
def _grid(n, density):
    """Geometry only. All sample locations fall on the fixed E018 kernel table."""
    radius = n//2+5
    stride = D//density
    u = np.arange(-radius*D+stride//2, radius*D, stride)
    idx = (np.arange(n)-n//2)[:, None]*D-u
    center = 17*D//2
    return idx+center


def _propose(obs, eps, tick, density, kind):
    """Discretized minimax primal. Multipliers are only guesses."""
    try:
        from scipy.optimize import linprog, OptimizeWarning
    except ImportError:
        return None

    n = len(obs)//2
    idx = _grid(n, density)
    size, width = len(obs), idx.shape[1]
    # unknowns = bounded f samples, reciprocal gain t, common offset a, slack r
    a = np.zeros((2*size+2, width+3))
    k = kernel()
    for start, shift in ((0, 0), (n, tick)):
        field = np.take(k, idx+shift, mode="clip")
        a[start:start+n, :width] = field/(density*S)
    a[:2*size, -1] = -1.
    rhs = np.zeros(len(a))
    rhs[:n], rhs[size:size+n] = obs[:n]+eps, -obs[:n]+eps
    if kind == INFLATE:
        bounds = [(0., 0.), (0., 0.)]
        rhs[n:size] = obs[n:]+(eps+.375)
        rhs[size+n:2*size] = -obs[n:]+(eps+.375)
    else:
        bounds = [(.8, 4/3), (None, None)]
        a[n:size, -3], a[n:size, -2] = -obs[n:], -1.
        if kind == FULL:
            a[-2:, -3] = -.125
            a[-2:, -2] = [1., -1.]
    a[size:2*size, :-1] = -a[:size, :-1]
    if kind != INFLATE:
        a[n:size, -3] -= eps
        a[size+n:2*size, -3] -= eps
    obj = np.zeros(width+3)
    obj[-1] = 1.
    try:
        with catch_warnings():
            filterwarnings("ignore", "Unrecognized options.*threads", OptimizeWarning)
            fit = linprog(obj, a, rhs, bounds=[(0., 1.)]*width+bounds+[(0., None)],
                          method="highs-ds", options={"threads": 1, "maxiter": 2000,
                          "primal_feasibility_tolerance": 1e-8,
                          "dual_feasibility_tolerance": 1e-8})
        mult = fit.ineqlin.marginals
        if mult is None:
            return None
        c = mult[:size]-mult[size:2*size]
        norm = np.abs(c).sum()
        if not 0 < norm < np.inf:
            return None
        col = np.rint((c/norm)*(MASS-2*size)).astype(np.int64).tolist()
        if kind == DIFF:
            col[n+int(np.argmax(abs(c[n:])))] -= sum(col[n:])
        return col if 0 < sum(map(abs, col)) <= MASS else None
    except (RuntimeError, ValueError, TypeError, ArithmeticError, AttributeError):
        return None


def _trim(v, e, observed, eps, kind, state, cuts):
    # Only connected endpoint pieces are sought. A failed proof never trims.
    lo, hi, used = state
    budget = 128 if kind == INFLATE else MAX_EVAL
    calls, queue = 0, [False, True]
    while queue and lo < hi and calls < CAP[kind] and used+2 <= budget:
        reverse = queue.pop(0)
        start, stop = (hi, lo) if reverse else (lo, hi)
        for density in ((8,) if kind == INFLATE else (8, 16)):
            if calls >= CAP[kind] or used+2 > budget:
                break
            calls += 1
            col = _propose(observed, eps, start, density, kind)
            if col is None:
                continue
            plane = separator(v, e, col, kind)
            path = _walk(plane, start, stop, budget-used)
            used += len(plane.values)
            if len(path) <= 1:
                continue
            if reverse:
                hi = path[-1]
                path.reverse()
            else:
                lo = path[-1]
            cuts.append(dict(kind=kind, column=col, ticks=path))
            queue.append(reverse)
            break
    return lo, hi, used


def certify(y, z, eps, *, mode=FULL):
    """JSON certificate. Optional ablations are 'inflated' and 'difference'."""
    if mode not in (FULL, INFLATE, DIFF):
        raise ValueError("unknown rule")
    v, e = observations(y, z, eps)
    cuts = []
    # Outside this numerical range do not ask the optimizer for directions.
    # The exact proof still uses the observations as supplied.
    if e <= 2 and all(abs(x) <= 4 for x in v):
        obs = np.asarray(v, dtype=float)
        state = (-LIMIT, LIMIT, 0)
        for kind in ((INFLATE, FULL) if mode == FULL else (mode,)):
            state = _trim(v, e, obs, float(e), kind, state, cuts)
    return report(v, e, mode, cuts)


def interval(y, z, eps):
    """Return a closed outer displacement hull, in samples, for z at i+d."""
    return tuple(certify(y, z, eps)["interval"])
