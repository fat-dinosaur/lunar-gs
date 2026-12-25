"""Shared P1 bounds for min(abs(residual), 5). No file access."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .inputs import MID, require

CAP = 5.
PAIRS = ((2, 3), (2, 8), (7, 8), (9, 8), (3, 8), (6, 8), (1, 8))
LEFT, RIGHT = np.asarray(PAIRS).T


def loss(x):
    return np.minimum(abs(x), CAP)


@lru_cache(maxsize=2)
def geometry(radius):
    # Integer node indices are flat indices in the full [south,east] array.
    r = int(radius/.75)
    triangles, nodes = [], []
    for i in range(-r, r+1):
        for j in range(-r, r+1):
            k = MID+i*17+j
            if i*i+j*j <= r*r:
                nodes.append(k)
            if i == r or j == r:
                continue
            # Keep the whole cell if its nearest point lies on or inside the disk.
            if min(i*i, (i+1)**2)+min(j*j, (j+1)**2) <= r*r:
                triangles.extend(((k, k+1, k+18), (k, k+17, k+18)))
    idx = np.array(triangles)
    xy = .75*(np.stack((idx % 17, idx//17), axis=-1)-8)
    # Inverse of rows (east, south, 1). Applies to values at the 3 vertices.
    inv = np.linalg.inv(np.concatenate((xy, np.ones((*idx.shape, 1))), axis=2))
    nodes.sort(key=lambda j: (j != MID, j))
    return SimpleNamespace(tri=idx, inv=inv, radius=radius, nodes=np.array(nodes))


def _hinge(lo, hi, t):
    """Upper bound on interpolated positive part minus positive part of interpolation."""
    p, n = np.maximum(hi-t, 0.), np.maximum(t-lo, 0.)
    return np.minimum(p, n)*np.divide(np.maximum(p, n), p+n, out=np.zeros_like(p), where=p+n > 0)


def _folds(x, tri):
    a, b, c = (x[:, i] for i in tri.T)
    lo = np.minimum(np.minimum(a, b), c)
    hi = np.maximum(np.maximum(a, b), c)
    return 2*_hinge(lo, hi, 0.), _hinge(lo, hi, -CAP)+_hinge(lo, hi, CAP)


def _peak(x, tri):
    y = abs(x)
    return np.maximum(np.maximum(y[:, tri[:, 0]], y[:, tri[:, 1]]), y[:, tri[:, 2]])


def envelope(g, residual, weights, allowance):
    """Weighted vertex gain, lower/upper defect and independent absolute cap by triangle.

    Shapes are [edge,10,289], [edge], [edge,10]. Only nodes in g.tri are required.
    The allowance includes the two endpoints, and is per method before contrasting.
    """
    t = g.tri
    count = len(t)
    if not len(weights):
        return (np.zeros((count, 3, 7)), np.zeros((2, count, 7)), np.zeros((count, 7)))
    require(np.isfinite(residual[:, :, np.unique(t)]).all() and np.isfinite(allowance).all()
            and (allowance >= 0).all(), "bad core")
    risk = np.einsum("e,emk->km", weights, loss(residual))
    vertex = (risk[:, LEFT]-risk[:, RIGHT])[t]
    folds = {m: _folds(residual[:, m], t) for m in set(LEFT) | set(RIGHT)}
    defect = np.zeros((2, count, 7))
    cap = np.zeros((count, 7))
    for j, (a, b) in enumerate(PAIRS):
        x, y = residual[:, a], residual[:, b]
        hp, hn = folds[a]
        kp, kn = folds[b]
        d = np.minimum(_peak(x-y, t), _peak(x+y, t))
        eta = (allowance[:, a]+allowance[:, b])[:, None]
        # Interpolate signed residuals first. Loss itself is neither convex nor concave.
        defect[0, :, j] = weights @ (np.minimum(hp+kn, 2*d)+eta)
        defect[1, :, j] = weights @ (np.minimum(hn+kp, 2*d)+eta)
        cap[:, j] = weights @ np.minimum(CAP, d+eta)
    return vertex, defect, cap


def extrema(g, components):
    """Outer bounds for one common vector over the closed disk."""
    v, defect, cap = components
    aff = g.inv @ v
    spread = g.radius*np.hypot(aff[:, 0], aff[:, 1])
    low = np.maximum(v.min(axis=1), aff[:, 2]-spread)-defect[0]
    high = np.minimum(v.max(axis=1), aff[:, 2]+spread)+defect[1]
    return np.stack((np.maximum(low, -cap).min(axis=0), np.minimum(high, cap).max(axis=0)))


def combined(g, pieces, single):
    """Only the Cartesian product of disks permits summing independent track extrema."""
    if single:
        return extrema(g, tuple(sum(x) for x in zip(*pieces, strict=True)))
    return sum(extrema(g, v) for v in pieces)


def node_extrema(nodes, gains, weights, single):
    """Exact extrema on the finite lattice. Tie order is origin then row-major."""
    if single:
        gains = gains.sum(axis=0, keepdims=True)
        weights = weights.sum(axis=0, keepdims=True)
    orbit = np.arange(len(gains))[:, None]
    pair = np.arange(len(PAIRS))[None, :]
    result = {}
    for tag, op in (("min", np.argmin), ("max", np.argmax)):
        i = op(gains, axis=1)
        result[tag] = dict(gain_m=gains[orbit, i, pair].sum(axis=0).tolist(),
                           index=nodes[i].T.tolist(), weight=weights[orbit, i].sum(axis=0).tolist())
    return result
