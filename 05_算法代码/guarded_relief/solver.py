"""Exact integer difference bounds and L1 optimization on each row of a 33 x 33 tile."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .operators import CENTER, N, SIDES, TICKS, _heights, _profile, _ticks, verify_action

JOINT = ("proposed1", "direct1", "projected", "risk", "proposed", "direct")


def _closure(cost):
    """All-pairs shortest paths. All entries finite, zero is the anchor index."""
    d = cost.copy()
    for k in range(len(d)):
        np.minimum(d, d[:, k, None] + d[None, k, :], out=d)
        if np.any(d.diagonal() < 0):
            raise ArithmeticError("negative cycle in action constraints")
    return d


def _row(z, a, b, q):
    """a = L-z and b = U-z in ticks. Return tight graph and farthest point targets."""
    lo = np.maximum(q * np.minimum(0, b), -4 * TICKS - z)
    hi = np.minimum(q * np.maximum(0, a), 4 * TICKS - z)
    # Include the anchor, initially connecting every pair via zero.
    graph = np.r_[0, hi][None, :] - np.r_[0, lo][:, None]
    np.fill_diagonal(graph, 0)
    edges = graph[1:, 1:]
    step = TICKS // 4
    for i, dz in enumerate(np.diff(z)):
        edges[i, i + 1] = min(edges[i, i + 1], step - dz)
        edges[i + 1, i] = min(edges[i + 1, i], step + dz)
    for j in SIDES:
        for left, right in ((CENTER, j), (j, CENTER)):
            limit = q * max(0, a[right] - b[left])
            edges[left, right] = min(edges[left, right], limit)
    if np.any(graph < 0):
        raise ArithmeticError("zero displacement should be feasible")
    return _closure(graph), lo + hi


def _lexicographic(d):
    """Fix columns in order, choosing the closest remaining value to zero."""
    lo, hi = -d[1:, 0], d[0, 1:].copy()
    for j in range(len(lo)):
        if lo[j] > hi[j]:
            raise ArithmeticError("empty tie interval")
        if lo[j] == hi[j]:
            continue
        value = min(hi[j], max(lo[j], 0))
        lo[j:] = np.maximum(lo[j:], value - d[j+1:, j+1])
        hi[j:] = np.minimum(hi[j:], value + d[j+1, j+1:])
    return lo


def _closest(d, target):
    """Exact L1 fit to integer displacement target. Tie break toward zero in column order."""
    # Clipping changes only an additive constant in the objective.
    p = np.clip(target, -d[1:, 0], d[0, 1:])
    g = np.maximum(0, p[None, :] - p[:, None] - d[1:, 1:])
    if not g.any():
        return p

    # Use the assignment only to propose a lower bound, then certify it with
    # integer primal/dual equality. Every endpoint may have one role of each kind.
    i, j = linear_sum_assignment(g, maximize=True)
    if len(np.unique(i)) != len(p) or len(np.unique(j)) != len(p):
        raise ArithmeticError("not a perfect assignment")
    positive = g[i, j] > 0
    i, j = i[positive], j[positive]
    bound = g[i, j].sum()
    outgoing = np.zeros(p.size, dtype=bool)
    incoming = np.zeros(p.size, dtype=bool)
    outgoing[i], incoming[j] = True, True
    tight = d.copy()
    tight[j + 1, i + 1] = -d[i + 1, j + 1]
    # Selected pairs need d_ij attained, v_i>=p_i and v_j<=p_j.
    # Any unused positive/negative part of the L1 cost must be zero.
    up, down = outgoing | ~incoming, incoming | ~outgoing
    tight[1:, 0][up] = -p[up]
    tight[0, 1:][down] = p[down]
    opt = _closure(tight)
    v = _lexicographic(opt)
    x = np.r_[0, v]
    if (np.any(x[None, :] - x[:, None] > tight)
            or np.abs(v - p).sum() != bound):
        raise ArithmeticError("exact optimum not certified")
    return v


def _optimize(initial_m, lower, upper, gs):
    """Run the six fixed objectives only after an external contract check."""
    z = _profile(initial_m, "initial_m")
    lo, hi = _ticks(lower, "lower"), _ticks(upper, "upper")
    if np.any(lo > hi) or np.any((lo + hi) % 2):
        raise ValueError("ordered box and representable midpoints required")
    p = np.rint(_heights(gs, "gs", limit=60) * TICKS).astype(np.int64) - z
    boundary = np.clip(z, lo, hi) - z
    middle = (lo + hi) // 2 - z
    out = {name: np.empty((N, N), dtype=np.float64) for name in JOINT}
    for y in range(N):
        for q in (1, 2):
            d, far = _row(z[y], lo[y] - z[y], hi[y] - z[y], q)
            if q == 1:
                targets = {"proposed1": p[y], "direct1": far}
            else:
                targets = {"projected": boundary[y], "risk": middle[y],
                           "proposed": p[y], "direct": far}
            for name, target in targets.items():
                out[name][y] = (z[y] + _closest(d, target)) / TICKS
    for name, x in out.items():
        verify_action(x, initial_m, lower, upper, q=1 if name.endswith("1") else 2)
    return out
