"""Floating search only. No LP result is accepted without integer verification."""
from math import comb, factorial
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.special import ndtr

from .proof import D, X, Q, U, weights, check_piece


def matrices(m, density, center):
    r = m+4
    edges = np.arange(-r*density, r*density+1)/density
    locations = np.arange(-m, m+1)+center
    x = locations[:, None]-edges

    def primitive(t):
        cdf = ndtr(t/.75)
        gauss = np.exp(-8*t*t/9)/(.75*np.sqrt(2*np.pi))
        return np.stack((t*cdf+9/16*gauss, cdf, gauss,
                         -16/9*t*gauss, ((16/9*t)**2-16/9)*gauss))

    mass = primitive(x+.5)-primitive(x-.5)
    return mass[:, :, :-1]-mass[:, :, 1:]


def propose(a, b, left, right, p, density, margin=0.):
    """Fit the coefficientwise noise box in the Bernstein basis."""
    n = len(a)
    m = n//2
    bins = 2*(m+4)*density
    r = (right-left)/X
    static = matrices(m, density, 0.)[0]
    shift = matrices(m, density, (left+right)/X)
    blocks = np.zeros((p+Q+1, n, p+1, bins))
    for j, row in enumerate(weights(p)):
        for i, k, v in row:
            blocks[j, :, i, :] += (v*r**k/(comb(p+Q, j)*factorial(k)))*shift[k]
    A = np.vstack([np.kron(np.eye(p+1), static), blocks.reshape(-1, (p+1)*bins)])
    y = np.r_[np.tile(np.asarray(a, float)-.5, p+1),
              np.tile(np.asarray(b, float)-.5, p+Q+1)]
    if p == 0 and left == right:
        A, y = A[:2*n], y[:2*n]
    # min t subject to |A c-y| <= t. Normalized coefficients c in [-.5,.5].
    rows, cols = A.shape
    if 2*rows > 1024 or cols+1 > 2048:
        raise RuntimeError("LP budget")
    matrix = np.full((2*rows, cols+1), -1.)
    scale = 1024.
    matrix[:rows, :-1] = A*scale
    matrix[rows:, :-1] = -A*scale
    objective = np.zeros(cols+1)
    objective[-1] = 1.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options.*threads", OptimizeWarning)
        result = linprog(objective, matrix, np.r_[y, -y]*scale, bounds=[(-.5+margin, .5-margin)]*cols+[(0., None)],
                         method="highs-ds", options={"threads": 1, "maxiter": 3000,
                         "primal_feasibility_tolerance": 1.e-8, "dual_feasibility_tolerance": 1.e-8})
    if result.x is None or not np.all(np.isfinite(result.x)):
        return None, np.inf
    coeff = np.clip(result.x[:-1], -.5, .5)
    controls = np.rint(coeff*(2*U)).astype(np.int64).reshape(p+1, bins).tolist()
    return (dict(left=left, right=right, density=density, controls=controls),
            float(np.max(abs(A@coeff-y))))


def attempt(a, b, eps, left, right, p, density):
    try:
        piece, cost = propose(a, b, left, right, p, density)
        if piece is None or cost > float(eps)+1.e-10:
            return None
        check_piece(a, b, eps, piece)
        return piece
    except (ValueError, ArithmeticError, RuntimeError):
        return None


def search(a, b, eps, lo, hi, budget=64):
    """Spend a bounded number of LPs, prioritizing a wide low-residual component."""
    density = 16 if len(a) <= 9 else 8
    calls, estimates, pieces = 0, {}, []

    def probe(tick):
        nonlocal calls
        if tick not in estimates and calls < 40:
            calls += 1
            try:
                _, cost = propose(a, b, tick, tick, 0, density)
            except (RuntimeError, ArithmeticError, ValueError):
                cost = np.inf
            estimates[tick] = cost
        return estimates.get(tick, np.inf)

    def accepted(tick):
        # A heuristic for choosing endpoints only. Never certifies a point.
        return probe(tick) <= float(eps)*(1.-1.e-5)

    for k in range(9):
        probe(lo+(hi-lo)*k//8)
    # Resolve narrow feasible valleys with progressively finer local probes.
    for _ in range(10):
        if any(accepted(t) for t in estimates):
            break
        best = min(estimates, key=estimates.get)
        grid = sorted(estimates)
        i = grid.index(best)
        for v in grid[max(i-1, 0):i+2]:
            probe((best+v)//2)
    good = sorted(t for t in estimates if accepted(t))
    if not good:
        return [], calls

    # The possible bridge between components must still pass a whole-interval
    # check. Locate two promising edges; no assumption of global monotonicity.
    def refine(x, far):
        for _ in range(10):
            if abs(far-x) <= 1 or calls >= 40:
                break
            trial = (far+x)//2
            if accepted(trial):
                x = trial
            else:
                far = trial
        return x

    left = refine(good[0], max((t for t in estimates if t < good[0]), default=lo))
    right = refine(good[-1], min((t for t in estimates if t > good[-1]), default=hi))
    if left >= right:
        return [], calls
    queue = [(left, right)]
    # Refuse failed pieces and subdivide without joining any unproved gap.
    while queue and calls < budget:
        k = max(range(len(queue)), key=lambda i: queue[i][1]-queue[i][0])
        x, y = queue.pop(k)
        degrees = (1, 2) if eps >= 1.e-6 else (2, 3)
        for p in degrees:
            if calls >= budget:
                break
            calls += 1
            piece = attempt(a, b, eps, x, y, p, density)
            if piece is not None:
                pieces.append(piece)
                break
        else:
            middle = (x+y)//2
            if x < middle < y:
                queue.extend([(x, middle), (middle, y)])
    return sorted(pieces, key=lambda c: c["left"]), calls
