"""Integer run encoding of positive-weight column sets on each zero-based native row."""
import numpy as np

from .layout import require


def _rows(lo, hi):
    first, last = int(lo.min()), int(hi.max())
    a = np.arange(first, last + 1)
    return a, np.full((len(lo), len(a)), 100000, dtype=np.int32), np.full((len(lo), len(a)), -1, dtype=np.int32)


def discrete_runs(u, v):
    """For row r, all labels strictly between v=r-1 and r+1. No zero-weight extension."""
    require(np.isfinite(u + v), "nonfinite native address")
    du, dv = np.diff(u, axis=1), np.diff(v, axis=1)
    require(np.max(abs(du)) < 1., "column holes")
    require((dv.min(axis=1) >= 0.) | (dv.max(axis=1) <= 0.), "line reversal")
    require((du.min(axis=1) >= 0.) | (du.max(axis=1) <= 0.), "column reversal")
    r, left, right = _rows(np.floor(v.min(axis=1)), np.ceil(v.max(axis=1)))
    for i, (x, y) in enumerate(zip(u, v)):
        if y[-1] < y[0]:
            x, y = x[::-1], y[::-1]
        a = np.searchsorted(y, r - 1, side="right")
        b = np.searchsorted(y, r + 1, side="left") - 1
        ok = a <= b
        x0, x1 = x[a[ok]], x[b[ok]]
        left[i, ok] = np.floor(np.minimum(x0, x1))
        right[i, ok] = np.ceil(np.maximum(x0, x1))
    return r, left, right


def rectangle_runs(u, v):
    """Outward interval endpoints -> row hulls of all enclosing rectangles, 1/4 px pad."""
    def limits(x):
        a = np.minimum(x.l[:, :-1], x.l[:, 1:])
        b = np.maximum(x.u[:, :-1], x.u[:, 1:])
        return (np.floor(np.nextafter(a - .25, -np.inf)).astype(np.int32),
                np.ceil(np.nextafter(b + .25, np.inf)).astype(np.int32))
    a, b = limits(u)
    c, d = limits(v)
    r, left, right = _rows(c, d)
    idx = np.arange(len(c))[:, None]
    require((d - c).max() <= 4, "too wide a height slab")
    for step in range(int((d - c).max()) + 1):
        row = np.minimum(c + step, d) - r[0]
        np.minimum.at(left, (idx, row), a)
        np.maximum.at(right, (idx, row), b)
    return r, left, right


def graph(runs):
    """Return all edges, including same-phase diagnostic, and one common row index."""
    _, l, r = runs
    out = np.full((len(l), len(l)), -1, dtype=np.int32)
    for i in range(len(l) - 1):
        ok = np.maximum(l[i], l[i+1:]) <= np.minimum(r[i], r[i+1:])
        j = np.flatnonzero(ok.any(axis=1))
        out[i, i + j + 1] = ok[j].argmax(axis=1)
    return out


def masks(a):
    return [format(sum(1 << int(j) for j in np.flatnonzero(row)), "x") for row in a]


def record(runs, uv=None):
    """Only positive addresses, no pixel data. Witness is (left, right, col, row, h-index, h-index)."""
    r, l, b = runs
    m = graph(runs)
    adj = m >= 0
    cross = adj[:49, 49:]
    out = {"edges": masks(cross), "within": [int(adj[:49, :49].sum()), int(adj[49:, 49:].sum())]}
    if uv is None:
        return out
    u, v = uv
    same = np.zeros_like(cross)
    w = []
    flx, fly = np.floor(u).astype(int), np.floor(v).astype(int)
    cex, cey = np.ceil(u).astype(int), np.ceil(v).astype(int)
    for i, j in zip(*np.nonzero(cross)):
        q = j + 49
        t = m[i, q]
        row, col = r[t], max(l[i, t], l[q, t])

        def index(p):
            return np.flatnonzero((flx[p] <= col) & (cex[p] >= col) &
                                  (fly[p] <= row) & (cey[p] >= row))[0]
        w.append(list(map(int, (i, j, col, row, index(i), index(q)))))
        same[i, j] = np.any((flx[i] <= cex[q]) & (flx[q] <= cex[i]) &
                            (fly[i] <= cey[q]) & (fly[q] <= cey[i]))
    out.update(same=masks(same), witnesses=w, visits=int(np.maximum(b - l + 1, 0).sum()))
    return out
