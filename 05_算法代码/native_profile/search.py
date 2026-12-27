"""Signed starts at a singular null, then bounded least squares on the profiled residual."""
from itertools import product
import numpy as np
from .projection import N
from .geometry import require

LO = np.array([-3., 0., -2.])
HI = np.array([3., 1., 2.])
TRUST = np.array([.8, 1., .35])
FACES = sorted(product((0, -1, 1), repeat=3), key=lambda v: sum(x != 0 for x in v))


def _box(h, g, low, high):
    """PSD quadratic plus small damping. First feasible KKT face is optimal."""
    best, value = np.zeros(3), 0.
    for face in FACES:
        act = np.array(face)
        # A fixed coordinate needs just one copy of its active face.
        fixed = high == low
        if (fixed & (act != -1)).any():
            continue
        step = np.where(act == 1, high, np.where(act == -1, low, 0.))
        free = act == 0
        if free.any():
            step[free] = np.linalg.solve(h[free][:, free], -(g+h@step)[free])
        if (step < low-1.e-11).any() or (step > high+1.e-11).any():
            continue
        step = np.clip(step, low, high)
        val = (2*g+h@step)@step
        if val < value:
            best, value = step, val
        if np.all(((g+h@step)*act)[~fixed] <= 1.e-12):
            break
    return best, -value


def _flat(problem, start=0.):
    """At d=0, only the effective gain is fitted. Return d and d*k directions."""
    state = problem.evaluate([0., 0., start], cone=True)
    for _ in range(8):
        a = state.theta[2]
        da = np.clip(-state.grad[2]/max(1.e-12, state.gram[2, 2]), -.35, .35)
        target = float(np.clip(a+da, -2., 2.))
        if abs(target-a) <= 1.e-9:
            return state, "stationary"
        for fraction in (1., .5, .25, .125):
            trial = problem.evaluate([0., 0., a+fraction*(target-a)], cone=True)
            if trial.loss < state.loss:
                state = trial
                break
        else:
            return state, "roundoff" if abs(target-a) < 1.e-7 else "stall"
    return state, "limit"


def _cone(flat, sign, fixed):
    """Minimize the gain-eliminated cone model on a triangle (or fixed-k ray)."""
    gram, grad = flat.gram, flat.grad
    denom = max(1.e-12, gram[2, 2])
    u = gram[2, :2]
    h = gram[:2, :2]-np.outer(u, u)/denom
    h = h+np.eye(2)*1.e-11*max(1., float(h.trace()))
    g = grad[:2]-u*grad[2]/denom
    pts = [np.zeros(2)]
    def edge(x, direction):
        t = -direction@(g+h@x)/max(1.e-25, direction@h@direction)
        return x+np.clip(t, 0., 1.)*direction
    for k in ((0., 1.) if fixed is None else (fixed,)):
        pts.append(edge(pts[0], sign*np.array([3., 3.*k])))
    if fixed is None:
        pts.append(edge(sign*np.array([3., 0.]), sign*np.array([0., 3.])))
        z = np.linalg.solve(h, -g)
        if 0 <= sign*z[1] <= sign*z[0] <= 3.:
            pts.append(z)
    z = min(pts, key=lambda x: (2*g+h@x)@x)
    d = z[0]
    if abs(d) < 1.e-10:
        return None
    a = flat.theta[2]-(grad[2]+u@z)/denom
    return np.clip([d, z[1]/d if fixed is None else fixed, a], LO, HI)


def _refine(problem, start, sign, fixed):
    lo, hi = LO.copy(), HI.copy()
    if sign == 1:
        lo[0] = 0.
    else:
        hi[0] = 0.
    if fixed is not None:
        lo[1] = hi[1] = fixed
    state = start
    for _ in range(10):
        x, h = state.theta, state.gram
        reg = 1.e-9*np.maximum(1.e-3, np.diag(h))
        step, expected = _box(h+np.diag(reg), state.grad, np.maximum(lo-x, -TRUST),
                              np.minimum(hi-x, TRUST))
        if expected <= 1.e-12*(1.+state.loss):
            return state, "stationary"
        for factor in (1., .5, .25, .125):
            trial = problem.evaluate(np.clip(x+factor*step, lo, hi))
            if trial.loss < state.loss:
                state = trial
                break
        else:
            return state, "stall"
    return state, "limit"


def search(problem, fixed=None):
    require(fixed is None or 0. <= fixed <= 1., "exponent")
    flat, status0 = _flat(problem)
    initial_status = status0
    tol = 1.e-13*(1.+flat.loss)
    branches = []
    if flat.loss > tol:
        for sign in (1, -1):
            initial = _cone(flat, sign, fixed)
            k = .5 if fixed is None else fixed
            starts = [[sign*d, k, flat.theta[2]] for d in (.6, 1.2, 1.8, 2.4, 3.)]
            if initial is not None:
                starts.insert(0, initial)
            start = min((problem.evaluate(x) for x in starts), key=lambda s: s.loss)
            branches.append(_refine(problem, start, sign, fixed))
    # A branch hitting zero may have found a better effective gain.
    for candidate, _ in branches:
        if candidate.theta[0] == 0. and candidate.loss < flat.loss:
            flat, status0 = _flat(problem, candidate.theta[2])
    u = flat.gram[:2, 2]
    null = flat.gram[:2, :2]-np.outer(u, u)/max(1.e-12, flat.gram[2, 2])
    eig = np.linalg.eigvalsh(null)
    best, status = flat, "flat"
    for candidate, why in branches:
        if candidate.loss < best.loss-tol and candidate.theta[0] != 0.:
            best, status = candidate, why
    d, k, a = best.theta
    selected = status0 in ("stationary", "roundoff") and status in ("flat", "stationary")
    good = selected and all(s == "stationary" for _, s in branches)
    support = max(0., min(flat.loss-best.loss, flat.sse-best.sse))
    return dict(depth_m=float(d), score=float(np.sqrt(support/N)),
                converged=bool(good), winner_converged=selected, status=status,
                flat_status=status0, initial_flat_status=initial_status,
                branches=[why for _, why in branches],
                exponent=float(k) if d != 0. else None, log_gain=float(a),
                flat_log_gain=float(flat.theta[2]), loss=best.loss, flat_loss=flat.loss,
                sse=best.sse, flat_sse=flat.sse, evals=problem.n_eval,
                max_normal=problem.max_normal, negative_fraction=best.neg,
                flat_eigen=eig.tolist(), at_depth_bound=bool(abs(d) >= 3.),
                at_gain_bound=bool(abs(a) >= 2.))
