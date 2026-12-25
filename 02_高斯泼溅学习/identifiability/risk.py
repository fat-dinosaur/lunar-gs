"""Two-template Gaussian risks and deterministic nuisance brackets (no lunar data)."""
import math
from itertools import product

import numpy as np
from scipy.optimize import brentq, minimize

GAINS = (0.90, 1.10)
SHIFT_PX = 0.20


def tail(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def selective(distance, coverage=1.0):
    """Return the threshold on |T| and the optimal error conditional on reporting."""
    if not math.isfinite(distance) or distance < 0 or not 0 < coverage <= 1:
        raise ValueError("finite nonnegative distance and positive coverage required")
    m = distance / 2
    if coverage == 1:
        return 0., tail(m)
    # Solve for t-m to avoid subtracting two large numbers in the first tail.
    b = math.sqrt(-2 * math.log(coverage)) + 2
    u = brentq(lambda x: tail(x) + tail(x + distance) - coverage,
               -m, b, xtol=1e-14)
    return u + m, (tail(u + distance) / coverage if distance else 0.5)


def pooled(distances, costs, coverage):
    """Optimal pooled risk with equal-weight, revealed scenes, E000 groups only."""
    d, h = np.asarray(distances, float), np.asarray(costs, float)
    if not 0 < coverage <= 1 or not (h > 0).all() or h.shape != d.shape:
        raise ValueError("invalid pooled experiment")
    target = len(d)*coverage
    if np.all(d == 0):
        # Constant posterior loss within each scene; randomize the last tie.
        return float(np.sort(h) @ np.clip(target - np.arange(len(d)), 0, 1)/(2*target))
    if not np.all(d > 0):
        raise ValueError("E000 groups must be all ties or all continuous")
    def integrals(log_q):
        # Keep points whose h/(1+exp(d |T|)) is below the common threshold.
        accepted = loss = 0.
        for distance, cost in zip(d, h):
            v = math.log(cost) - log_q
            t = (v + math.log1p(-math.exp(-v))) / distance if v > math.log(2) else 0.
            wrong = tail(t + distance/2)
            accepted += wrong + tail(t - distance/2)
            loss += cost * wrong
        return accepted, loss
    hi = math.log(h.max())
    low = hi - 1
    while integrals(low)[0] > target:
        low = hi - 2*(hi-low)
    q = brentq(lambda x: integrals(x)[0] - target, low, hi)
    return integrals(q)[1]/target


def frame_columns(frame, center):
    """A fixed template and the two horizontal one-pixel differences, edge replicated."""
    padded = np.pad(frame, ((0, 0), (1, 1)), mode="edge")
    A = np.stack([frame, padded[:, :-2] - frame, padded[:, 2:] - frame], -1).reshape(-1, 3)
    return A - A.mean(axis=0) if center else A


def gain_distance(x, y, gains=GAINS):
    """Exact closest segments for positive gains. A common rescaling hits the lower edge."""
    lo, hi = gains

    def one(a, b):
        v = b @ b
        scale = np.clip(lo * (a @ b) / v, lo, hi) if v else lo
        return np.linalg.norm(lo*a - scale*b)
    return min(one(x, y), one(y, x))


def vertices(gains, shift):
    """(g, g*left, g*right) at all feasible corners, before multiplication by A."""
    return np.array([(g, g*l, g*r) for g in gains
                     for l, r in ((0, 0), (shift, 0), (0, shift))])


def frame_bounds(P, M, gains=GAINS, shift=SHIFT_PX):
    """Return a feasible pair distance and a guaranteed linear separation in intensity units.

    P and M have three columns per frame. Optimizer accuracy affects tightness only.
    """
    if gains[0] <= 0 or gains[0] > gains[1] or not 0 <= shift <= 1:
        raise ValueError("invalid nuisance bounds")
    A = np.column_stack((P, -M))
    R = np.linalg.qr(A, mode="r")
    G = R.T @ R
    lo, hi = gains
    # Fit four actual sign pairs and the relaxed hull. Project solver output
    # back to each feasible polygon even if optimization stops early.
    limits = np.array([[shift, -1., -1., 0., 0., 0.], [0., 0., 0., shift, -1., -1.]])
    constraints = dict(type="ineq", fun=lambda x: limits @ x, jac=lambda x: limits)
    x0 = np.array([lo, 0., 0.]*2)
    V = vertices(gains, shift)
    witness = np.linalg.norm(R @ x0)
    margin = 0.
    for signs in [*product((-1, 1), repeat=2), (0, 0)]:
        bounds = []
        for sign in signs:
            bounds.extend([gains, (0., hi*shift if sign <= 0 else 0.),
                           (0., hi*shift if sign >= 0 else 0.)])
        def objective(x):
            v = R @ x
            return 0.5 * (v @ v), G @ x
        res = minimize(objective, x0, jac=True, method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"ftol": 1e-14, "maxiter": 100})
        if not np.isfinite(res.x).all():
            raise ArithmeticError("non-finite fit")
        x = np.clip(res.x, *np.array(bounds).T)
        for part in (x[:3], x[3:]):
            if part[1:].sum() > shift * part[0]:
                part[1:] *= shift * part[0] / part[1:].sum()
        direction = R @ x
        norm = np.linalg.norm(direction)
        if signs != (0, 0):  # a two-sided mixture need not be a realizable shift
            witness = min(witness, norm)
        if norm > 1e-12:
            dots = R.T @ (direction / norm)
            # Negative sign on M was already included in A.
            margin = max(margin, np.min(V @ dots[:3]) + np.min(V @ dots[3:]))
    if margin > witness + 1e-9:
        raise ArithmeticError("inconsistent support gap")
    return witness, min(margin, witness)


def nuisance(positive, mimic, sigma):
    """Separate deterministic nuisances per frame and per hypothesis, noise added last."""
    distances = []
    for a, b in zip(positive, mimic, strict=True):
        p, m = frame_columns(a, False), frame_columns(b, False)
        pc, mc = frame_columns(a, True), frame_columns(b, True)
        distances.append([np.linalg.norm(pc[:, 0] - mc[:, 0]),
                          gain_distance(p[:, 0], m[:, 0]),
                          gain_distance(pc[:, 0], mc[:, 0]),
                          *frame_bounds(p, m, gains=(1., 1.)),
                          *frame_bounds(pc, mc)])
    return np.linalg.norm(distances, axis=0) / sigma
