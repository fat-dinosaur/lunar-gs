"""Outer bounds for differences with a common rigid pose on P1 charts."""
import numpy as np


def _upper_turn(a, b, alpha):
    """Max a*(cos(theta)-1)+b*sin(theta) on [-alpha,alpha] in radians."""
    endpoint = -2.*a*np.sin(.5*alpha)**2+np.abs(b)*np.sin(alpha)
    interior = np.hypot(a, b)-a
    return np.maximum(0., np.where(np.abs(np.arctan2(b, a)) <= alpha, interior, endpoint))


def _boxes(t, divisions):
    # A coarse box, then a disk-covering refinement. Partial boundary boxes stay.
    if divisions == 1 or not t:
        return np.zeros((1, 2)), np.array([t])
    half = t/divisions
    axis = (2*np.arange(divisions)+1-divisions)*half
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    keep = np.linalg.norm(np.maximum(abs(xy)-half, 0.), axis=1) <= t+1.e-9
    return np.vstack(([0., 0.], xy[keep])), np.r_[t, np.full(keep.sum(), half)]


def _dot(x, y):
    return np.einsum("...k,...k->...", x, y)


def _slope_matrix(x):
    # Centered least squares for each local sheet. Any finite slope is admissible.
    xc = x-x.mean(axis=0)
    gram = xc.T@xc
    a, b, c = gram[0, 0], gram[0, 1], gram[1, 1]
    det = a*c-b*b
    if det <= 1.e-12*(a+c)**2:
        return np.zeros_like(x)
    return xc@np.array([[c, -b], [-b, a]])/det


class Cover:
    """Geometry-only ragged arrays of nodes that can support each translated beam."""

    def __init__(self, grid, centers, arms, radius, translation, alpha, independent,
                 pairs, divisions, build, tolerance):
        self.t, self.alpha, self.u, self.arms = translation, alpha, independent, arms
        self.i, self.j = pairs.T
        self.box, self.half = _boxes(translation, divisions)
        self.q, self.m = len(self.box), len(centers)
        reach = radius+independent+2*np.linalg.norm(arms, axis=1)*np.sin(.5*alpha)
        nodes, rel, fit, counts = [], [], [], []
        axis = (np.arange(grid.n)-grid.n//2)*grid.step_m
        for tc, half in zip(self.box, self.half):
            for p, w, possible in zip(centers, reach, build):
                # A cell touching the swept support has all its corners within
                # this Minkowski sum of box, disk and one-node Chebyshev halo.
                if possible:
                    margin = w+half+grid.step_m+tolerance
                    col = np.flatnonzero(abs(axis-p[0]-tc[0]) <= margin)
                    row = np.flatnonzero(abs(axis-p[1]-tc[1]) <= margin)
                    ix, iy = np.meshgrid(col, row)
                    delta = np.column_stack((axis[ix.ravel()], axis[iy.ravel()]))-p
                    a = np.maximum(abs(delta-tc)-half-grid.step_m, 0.)
                    b = np.maximum(abs(delta)-grid.step_m, 0.)
                    use = ((_dot(a, a) <= (w+tolerance)**2)
                           & (_dot(b, b) <= (w+translation+tolerance)**2))
                    idx, x = (iy*grid.n+ix).ravel()[use], delta[use]
                    if not len(idx):
                        raise ArithmeticError("translation cover lost a support")
                else:
                    # Excluded before computing any output for this beam.
                    idx, x = np.array([0]), np.zeros((1, 2))
                nodes.append(idx)
                rel.append(x)
                fit.append(_slope_matrix(x))
                counts.append(len(idx))
        self.nodes = np.concatenate(nodes)
        self.x, self.ls = np.vstack(rel), np.vstack(fit)
        self.start = np.cumsum(np.r_[0, counts[:-1]])
        self.owner = np.repeat(np.arange(len(counts)), counts)

    def _terms(self, beta):
        # Express beta dot (R-I) arm as a*(cos-1)+b*sin.
        a = _dot(beta, self.arms)
        b = beta[..., 1]*self.arms[:, 0]-beta[..., 0]*self.arms[:, 1]
        independent = np.linalg.norm(beta, axis=-1)*self.u
        return a, b, independent

    def _motion(self, beta, a, b, u):
        # Exact support of the translation disk, intersected with the support
        # of this box. The minimum is an upper bound for their intersection.
        disk = self.t*np.linalg.norm(beta, axis=-1)
        center = _dot(beta, self.box[:, None, :])
        width = self.half[:, None]*abs(beta).sum(axis=-1)
        low, high = -np.minimum(disk, width-center), np.minimum(disk, width+center)
        return (low-u-_upper_turn(-a, -b, self.alpha),
                high+u+_upper_turn(a, b, self.alpha), low, high)

    def apply(self, z, good, full):
        i, j = self.i, self.j
        shape = (self.q, self.m)
        # A full support implies all vertices retained for its sheets are valid.
        if not good.all():
            holes = np.logical_or.reduceat(~good[self.nodes], self.start).reshape(shape)
            if (holes & full).any():
                raise ArithmeticError("invalid node inside accepted support")
        v = z[self.nodes]
        v = np.where(full[self.owner % self.m], v, 0.)
        origin = v[self.start][self.owner]
        fit = np.add.reduceat((v-origin)[:, None]*self.ls, self.start, axis=0).reshape(*shape, 2)
        by_point, by_pair = [], []
        for beta in (np.zeros_like(fit), fit, np.broadcast_to(fit[:1], fit.shape)):
            residual = v-_dot(self.x, beta.reshape(-1, 2)[self.owner])
            lo = np.minimum.reduceat(residual, self.start).reshape(shape)
            hi = np.maximum.reduceat(residual, self.start).reshape(shape)
            a, b, u = self._terms(beta)
            pl, ph, tl, th = self._motion(beta, a, b, u)
            by_point.append(np.stack((lo+pl, hi+ph, lo+tl, hi+th), axis=-1))
            dl, dh, dtl, dth = self._motion(beta[:, j]-beta[:, i], a[:, j]-a[:, i],
                                             b[:, j]-b[:, i], u[:, i]+u[:, j])
            by_pair.append(np.stack((lo[:, j]-hi[:, i]+dl, hi[:, j]-lo[:, i]+dh,
                                     lo[:, j]-hi[:, i]+dtl, hi[:, j]-lo[:, i]+dth), axis=-1))

        def combine(sheets):
            # Intersect valid sheets within a box. Take the hull over the union
            # of boxes. Intersect that hull with the coarse full-domain bound.
            sign = np.array([-1., 1., -1., 1.])
            boxes = np.min(np.stack(sheets)*sign, axis=0)
            if self.q == 1:
                return boxes[0]*sign
            return np.minimum(boxes[0], boxes[1:].max(axis=0))*sign

        point, pair = combine(by_point), combine(by_pair)
        separate = point[j]-point[i][:, [1, 0, 3, 2]]
        pair[:, ::2] = np.maximum(pair[:, ::2], separate[:, ::2])
        pair[:, 1::2] = np.minimum(pair[:, 1::2], separate[:, 1::2])
        return point, separate, pair
