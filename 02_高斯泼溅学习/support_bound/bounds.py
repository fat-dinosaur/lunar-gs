"""NumPy calculations for a frozen nadir field. Heights in metres, near first."""
import numpy as np


def footprint(z_m, logits, sigma=.45, radius=2):
    """Truncated integer lattice, clipped at edges. Independent of torch and tiles."""
    z, a = np.asarray(z_m, float), np.asarray(logits, float)
    if z.ndim != 2 or a.shape != z.shape or not np.isfinite([z, a]).all() or sigma <= 0:
        raise ValueError("invalid field")
    # Columns enumerate (dy, dx) in the same order as the renderer before sorting.
    rows, cols = np.indices(z.shape)
    offsets = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    y, x = rows[..., None]+dy.ravel(), cols[..., None]+dx.ravel()
    inside = (y >= 0) & (y < z.shape[0]) & (x >= 0) & (x < z.shape[1])
    y, x = np.clip(y, 0, z.shape[0]-1), np.clip(x, 0, z.shape[1]-1)
    h = z[y, x]
    peak = .995*np.exp(-np.logaddexp(0., -a))
    alpha = peak[y, x]*np.exp(-.5*(dy**2+dx**2).ravel()/sigma**2)*inside
    order = np.argsort(-h, axis=-1, kind="stable")
    h, alpha = [np.take_along_axis(b, order, -1) for b in (h, alpha)]
    trans = np.ones_like(h)
    trans[..., 1:] = np.cumprod(1-alpha[..., :-1], axis=-1)
    return h, trans*alpha


def rays(heights, weights):
    """Compact positives first. Zeros are padding, never possible recipients of mass."""
    z, w = np.asarray(heights, float), np.asarray(weights, float)
    if (z.ndim != 2 or w.shape != z.shape or not z.size or not np.isfinite([z, w]).all()
            or np.any(w < 0) or np.any(w.sum(axis=1) <= 0)):
        raise ValueError("require finite nonempty visible rows")
    idx = np.argsort(np.where(w > 0, -z, np.inf), axis=1, kind="stable")
    h, p = (np.take_along_axis(x, idx, 1) for x in (z, w))
    return h, p/p.sum(axis=1, keepdims=True)


def extent(h, p, threshold=0.):
    active = (p > 0) & (p >= threshold)
    if not np.all(active.any(axis=1)):
        raise ValueError("threshold empties a pixel; define the common support first")
    return np.where(active, h, np.inf).min(1), np.where(active, h, -np.inf).max(1)


def cdf(p):
    total = p.cumsum(axis=1)
    return total/total[:, -1:]


def quantile(h, p, q):
    """First positive contributor reaching q; at 0 and 1 use extreme support."""
    if not 0 <= q <= 1:
        raise ValueError("q outside [0,1]")
    if q == 1:
        return extent(h, p)[0]
    idx = (cdf(p) < q).sum(axis=1)
    return h[np.arange(len(idx)), idx]


def readouts(h, p):
    return {"mean": (h*p).sum(axis=1), "median": quantile(h, p, .5),
            "mode": h[np.arange(len(h)), p.argmax(axis=1)]}


def depth(values, rim):
    """Input already limited to common rim and floor, in that union only."""
    if rim.dtype != bool or rim.shape != values.shape or not rim.any() or rim.all():
        raise ValueError("need both disjoint zones")
    return float(np.median(values[rim])-np.median(values[~rim]))


def interval(lo, hi, rim, counts=None):
    """Independent-pixel sharp extrema, optionally retain at least k per zone."""
    if (lo.shape != hi.shape or lo.shape != rim.shape or rim.dtype != bool
            or np.any(lo > hi) or not np.isfinite([lo, hi]).all()):
        raise ValueError("invalid interval array")
    kr, kf = counts if counts is not None else (rim.sum(), (~rim).sum())
    if not (1 <= kr <= rim.sum() and 1 <= kf <= (~rim).sum()):
        raise ValueError("insufficient available pixels")
    lower = np.median(np.sort(lo[rim])[:kr])-np.median(np.sort(hi[~rim])[-kf:])
    upper = np.median(np.sort(hi[rim])[-kr:])-np.median(np.sort(lo[~rim])[:kf])
    return float(lower), float(upper)


def gap(target, limits):
    return max(0., limits[0]-target, target-limits[1])


def shared_quantile(h, p, rim):
    """Attainable endpoints for one common q. Exhaust right-closed CDF cells in batches."""
    f = cdf(p)
    events = np.unique(np.r_[f[p > 0], 1.])
    low, high = (np.inf, None), (-np.inf, None)
    for j in range(0, len(events), 512):
        qs = events[j:j+512]
        values = np.stack([row[np.searchsorted(F, qs, side="left")] for F, row in zip(f, h)])
        if qs[-1] == 1.:
            values[:, -1] = extent(h, p)[0]
        depths = np.median(values[rim], axis=0)-np.median(values[~rim], axis=0)
        for i in (depths.argmin(), depths.argmax()):
            point = (float(depths[i]), float(qs[i]))
            low, high = min(low, point), max(high, point)
    return low, high


def mode_cost(p):
    """Infimum TV for making item i a co-winner. Tie flag includes first-index policy."""
    s = np.sort(p, axis=1)[:, ::-1]
    running = np.zeros(len(p))
    level = p.copy()
    for k, wk in enumerate(s.T, start=1):
        running += wk
        level = np.maximum(level, (running[:, None]+p)/(k+1))
    level = np.minimum(level, s[:, :1])
    cost = np.maximum(level-p, 0.)
    earlier = np.maximum.accumulate(np.column_stack((np.full(len(p), -1.), p[:, :-1])), axis=1)
    return cost, earlier < level


def tv_ranges(h, p, delta, q=.5):
    """Sharp pixel intervals under independent normalized TV balls, fixed support universe."""
    if not 0 <= delta <= 1 or not 0 < q <= 1:
        raise ValueError("invalid TV budget or quantile")

    def lift(z, mass, top):
        # Increase the expectation: drain from the lowest heights up, pour into top.
        rev = mass[:, ::-1]
        before = np.cumsum(rev, axis=1)-rev
        take = np.minimum(rev, np.maximum(0., delta-before))
        return (z*mass).sum(1) + (take*(top[:, None]-z[:, ::-1])).sum(1)

    lo, hi = extent(h, p)
    largest = lift(h, p, hi)
    smallest = -lift(-h[:, ::-1], p[:, ::-1], -lo)
    cost, win_tie = mode_cost(p)
    # For a fixed tie rule, an exact boundary is feasible only if earlier entries lose.
    possible = (p > 0) & ((cost < delta) | ((cost == delta) & win_tie))
    return {
        "mean": (smallest, largest),
        "quantile": (quantile(h, p, min(1., q+delta)), quantile(h, p, max(0., q-delta))),
        "mode": (np.where(possible, h, np.inf).min(1), np.where(possible, h, -np.inf).max(1)),
    }
