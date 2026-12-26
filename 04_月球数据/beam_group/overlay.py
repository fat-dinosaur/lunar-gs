"""A second, correlated bound using two overlaid P1 meshes under the same shift."""
import numpy as np

import laser_support as e007
if hasattr(e007, "__path__"):
    from laser_support.laser_kernels import center_stencil
else:
    from laser_support import center_stencil


def _phases(dx, dy):
    """Intersection classes of x=k, y=k and y-x=k in two offset triangulations."""
    x, y, d = (0., -dx), (0., -dy), (0., dx-dy)
    points = [(a, b) for a in x for b in y]
    points += [(a, a+c) for a in x for c in d]
    points += [(b-c, b) for b in y for c in d]
    # Equivalent lattice phases may arise from different incident edges.
    return np.unique(np.round(np.mod(points, 1.), 12) % 1., axis=0)


def _vertices(n, ci, cj, q):
    """Superset of vertices of all overlap polygons touching a disk of radius q."""
    phases = _phases(*(cj-ci))
    x = np.arange(np.floor(ci[0]-q)-1, np.ceil(ci[0]+q)+2)
    y = np.arange(np.floor(ci[1]-q)-1, np.ceil(ci[1]+q)+2)
    lattice = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    xy = (lattice[:, None, :]+phases).reshape(-1, 2)
    delta = xy-ci
    valid = np.ones(len(xy), bool)
    nodes, weights = [], []
    for c in (ci, cj):
        coord = c+delta
        valid &= ((coord >= -1.e-11) & (coord <= n-1+1.e-11)).all(axis=1)
        idx, w = center_stencil(n, *np.clip(coord, 0., n-1).T)
        # Every positive-weight node at a needed vertex belongs to a cell
        # touching the swept disk. Extra vertices need not have valid data.
        dx = np.maximum(abs(idx % n-c[0])-1., 0.)
        dy = np.maximum(abs(idx//n-c[1])-1., 0.)
        w[w < 2.e-11] = 0.
        valid &= ((np.hypot(dx, dy) <= q+1.e-10) | (w == 0.)).all(axis=1)
        nodes.append(idx)
        weights.append(w/w.sum(axis=1, keepdims=True))
    idx = np.column_stack(nodes)[valid]
    w = np.column_stack((-weights[0], weights[1]))[valid]
    if not len(idx):
        raise ArithmeticError("empty P1 overlay")
    return idx, w


class Overlay:
    """Bound the translated pointwise difference, then integrate in matched coordinates."""

    def __init__(self, grid, centers, radii, t, extra, pairs, build):
        self.i, self.j = pairs.T
        self.pairs = pairs
        self.extra = extra
        self.n, self.g = grid.n, grid.step_m
        c = self.n//2+centers/self.g
        self.q = (t+np.minimum(radii[self.i], radii[self.j]))/self.g
        self.expand = np.stack((radii[self.i], radii[self.j]), axis=1)
        self.expand -= self.expand.min(axis=1, keepdims=True)
        nodes, weights, counts = [], [], []
        for (i, j), q in zip(pairs, self.q):
            if build[i] and build[j]:
                idx, w = _vertices(self.n, c[i], c[j], q)
            else:
                idx, w = np.zeros((1, 8), int), np.zeros((1, 8))
            nodes.append(idx)
            weights.append(w)
            counts.append(len(idx))
        self.idx = np.vstack(nodes)
        self.w = np.vstack(weights)
        self.start = np.cumsum([0, *counts[:-1]], dtype=int)
        # All cells intersecting a beam's swept domain lie in its coarse sheet.
        self.cells = []
        for p, r, use in zip(c, (t+radii+extra)/self.g, build):
            if not use:
                self.cells.append(np.array([], dtype=int))
                continue
            d = np.arange(self.n-1)+.5
            dx = np.maximum(abs(d-p[0])-.5, 0.)
            dy = np.maximum(abs(d-p[1])-.5, 0.)
            row, col = np.nonzero(dx**2+dy[:, None]**2 <= (r+1.e-10)**2)
            self.cells.append(row*self.n+col)

    def apply(self, z, full):
        p = np.einsum("ij,ij->i", z[self.idx], self.w)
        lo, hi = np.minimum.reduceat(p, self.start), np.maximum.reduceat(p, self.start)
        lip = np.zeros(len(full))
        for k, cells in enumerate(self.cells):
            if not full[k]:
                continue
            a, b, c, d = z[cells], z[cells+1], z[cells+self.n], z[cells+self.n+1]
            lip[k] = max(np.max(np.hypot(b-a, d-b)), np.max(np.hypot(d-c, c-a)))/self.g
        extra_radius = (lip[self.pairs]*self.expand).sum(axis=1)
        extra_pose = (lip[self.pairs]*self.extra[self.pairs]).sum(axis=1)
        width = extra_radius+extra_pose
        return np.column_stack((lo-width, hi+width, lo-extra_radius, hi+extra_radius))
