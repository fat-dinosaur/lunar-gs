"""Verify canonical optimality by tight-constraint directions. NumPy only, no solver."""
import numpy as np

from .operators import CENTER, N, SIDES, TICKS, _heights, _ticks, verify_action


def _tight(x, z, lo, hi, q):
    """Arc i -> j means a feasible variation satisfies h_j <= h_i. Anchor is last."""
    a, b, v = lo - z, hi - z, x - z
    edges = np.eye(N + 1, dtype=bool)
    edges[N, :N] = (v == q * np.maximum(0, a)) | (x == 4 * TICKS)
    edges[:N, N] = (v == q * np.minimum(0, b)) | (x == -4 * TICKS)
    i = np.arange(N - 1)
    edges[i, i + 1] = np.diff(x) == TICKS // 4
    edges[i + 1, i] = np.diff(x) == -TICKS // 4
    for j in SIDES:
        w = v[j] - v[CENTER]
        edges[CENTER, j] = w == q * max(0, a[j] - b[CENTER])
        edges[j, CENTER] = w == q * min(0, b[j] - a[CENTER])
    for k in range(N + 1):
        edges |= edges[:, k, None] & edges[None, k, :]
    return edges


def _direction(reach, benefits, inward):
    """A positive step at j requires at least as large a step at each ancestor."""
    unpaid = ~benefits
    pairs = {}  # cost vertex -> benefit vertex

    def augment(j, visited):
        for i in np.flatnonzero(unpaid & reach[:N, j]):
            if i in visited:
                continue
            visited.add(i)
            if i not in pairs or augment(pairs[i], visited):
                pairs[i] = j
                return True
        return False

    for j in np.flatnonzero(benefits & ~reach[N, :N]):
        if not augment(j, set()):
            raise ValueError("an improving feasible direction exists")

    # A zero-cost step cannot use unmatched costs and must move each
    # matched pair equally. Test each inward step with the earlier columns fixed.
    linked = reach.copy()
    for i, j in pairs.items():
        linked[j, i] = True
        unpaid[i] = False
    if pairs:
        for k in range(N + 1):
            linked |= linked[:, k, None] & linked[None, k, :]
    frozen = np.any(linked[np.r_[unpaid, True]], axis=0)
    for j in np.flatnonzero(inward & ~frozen[:N]):
        if not np.any(linked[:j, j]):
            raise ValueError("a lexicographically closer optimum exists")


def verify_optimum(x, initial_m, lower, upper, *, name, gs=None):
    """Independently verify feasibility, objective optimality and canonical tie break."""
    q = 1 if name in ("proposed1", "direct1") else 2
    verify_action(x, initial_m, lower, upper, q=q)
    v, z = _ticks(x, "estimate"), _ticks(initial_m, "initial_m")
    lo, hi = _ticks(lower, "lower"), _ticks(upper, "upper")
    if name in ("proposed", "proposed1"):
        target2 = 2 * np.rint(_heights(gs, "gs", limit=60) * TICKS).astype(np.int64)
    elif name in ("direct", "direct1"):
        target2 = 2 * np.where(z < lo, 4 * TICKS, np.where(z > hi, -4 * TICKS, z))
    elif name == "risk":
        target2 = lo + hi
    elif name == "projected":
        target2 = 2 * np.clip(z, lo, hi)
    else:
        raise ValueError("unknown E016 objective")

    for y in range(N):
        connected = _tight(v[y], z[y], lo[y], hi[y], q)
        for sign in (1, -1):
            try:
                _direction(connected if sign == 1 else connected.T,
                           sign * (target2[y] - 2 * v[y]) > 0,
                           sign * (z[y] - v[y]) > 0)
            except ValueError as error:
                raise ValueError(f"{name}, row {y}, direction {sign}: {error}") from error
    return True
