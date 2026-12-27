"""Continuous, centred one-pixel box approximations on a local plane. No raster."""
from itertools import combinations, product
import numpy as np
from ratio import require


def area(pts):
    if len(pts) < 3:
        return 0.
    x, y = pts.T
    return abs(x @ np.roll(y, -1)-y @ np.roll(x, -1))/2.


def overlap(j1, j2, delta):
    """Exact straight-edge geometry up to roundoff. A2 centre displaced by delta m."""
    a = np.vstack((j1, -j1, j2, -j2))
    b = .5+np.r_[np.zeros(4), j2 @ delta, -j2 @ delta]
    pts = []
    for i, j in combinations(range(8), 2):
        m = a[[i, j]]
        if abs(np.linalg.det(m)) > 1.e-14:
            x = np.linalg.solve(m, b[[i, j]])
            if np.all(a @ x <= b+1.e-12):
                pts.append(x)
    if len(pts) < 3:
        return 0.
    points = np.unique(pts, axis=0)
    return area(points[np.argsort(np.arctan2(*(points-points.mean(axis=0)).T[::-1]))])


def weights(row, dx):
    j1, j2 = (view["J"][:, :2] for view in row["views"])
    a = 1./abs(np.linalg.det([j1, j2]))
    common = overlap(j1, j2, [dx, 0.])
    q = common/a
    require((q > 0.) & (q <= 1.+1.e-12), "invalid overlap")
    q[abs(q-1.) < 1.e-13] = 1.
    return a, common, np.array([[q[0], 1.-q[0], 0.], [q[1], 0., 1.-q[1]]])


def ratio_range(w, lo, hi):
    """Sharp material-only log-ratio interval over lo <= rho <= hi."""
    require(0. < lo <= hi, "albedo")
    a, b = w @ np.array(list(product((lo, hi), repeat=w.shape[1]))).T
    return np.log([min(b/a), max(b/a)])


def match(w, target):
    """Flat mean targets relative to a uniform 0.4 tilted scene. Minimize max contrast."""
    u, v = target-1.
    a, b = w[:, 0]
    require(0. < min(a, b) < 1. and max(a, b) <= 1., "nonidentical footprints")
    t = max(abs(u), abs(v), abs(b*u-a*v)/(b*(1.-a)+a*(1.-b)))
    left = max(-t, (u-t*(1.-a))/a, (v-t*(1.-b))/b)
    right = min(t, (u+t*(1.-a))/a, (v+t*(1.-b))/b)
    require(left <= right+1.e-12, "empty interval")
    common = (left+right)/2.
    extra = np.divide(target-1.-w[:, 0]*common, 1.-w[:, 0], out=np.zeros(2), where=w[:, 0]<1.)
    r = np.r_[common, np.clip(extra, -t, t)]
    require(max(abs(r)) <= t+1.e-12, "contrast")
    rho = .4*(1.+r)
    require(abs(w @ rho-.4*target) < 5.e-14, "mismatch")
    return t, rho
