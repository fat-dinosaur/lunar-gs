"""Synthetic P1 chart to same-frame shift table. Exact disk moments in real arithmetic."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

import laser_support as e007
if hasattr(e007, "__path__"):
    from laser_support.laser_kernels import center_stencil
else:
    from laser_support import center_stencil


def _dot(a, b):
    return np.einsum("...k,...k->...", a, b)


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _sector(a, b, r):
    """Signed area and first moment of an oriented circular sector."""
    def unit(x):
        return x/np.maximum(np.sqrt(_dot(x, x)), 1.e-300)[..., None]
    angle = np.arctan2(_cross(a, b), _dot(a, b))
    diff = unit(b)-unit(a)
    return .5*r*r*angle, (r**3/3.)*np.stack([diff[..., 1], -diff[..., 0]], axis=-1)


@lru_cache(maxsize=256)
def _disk(r, fx, fy):
    """Integrate the barycentric basis on disk-clipped triangles in cell units."""
    xx = np.arange(np.floor(fx-r), np.floor(fx+r)+1, dtype=int)
    yy = np.arange(np.floor(fy-r), np.floor(fy+r)+1, dtype=int)
    x, y = np.meshgrid(xx, yy)
    base = np.column_stack((x.ravel(), y.ravel()))
    corners = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]])
    indices = (base[:, None, None, :]+corners).reshape(-1, 3, 2)
    a = indices-[fx, fy]
    b = a[:, [1, 2, 0]]
    d = b-a
    length2 = _dot(d, d)
    mid = -_dot(a, d)/length2
    delta = np.sqrt(np.maximum(0., (r*r-_cross(a, d)**2/length2)/length2))
    p = a+np.clip(mid-delta, 0., 1.)[..., None]*d
    q = a+np.clip(mid+delta, 0., 1.)[..., None]*d
    # Treat unclipped endpoints exactly, including a vertex at the disk center.
    p = np.where((mid-delta >= 1.)[..., None], b, p)
    q = np.where((mid+delta >= 1.)[..., None], b, q)
    area1, moment1 = _sector(a, p, r)
    area2, moment2 = _sector(q, b, r)
    chord = _cross(p, q)
    area = (area1+area2+.5*chord).sum(axis=1)
    moment = (moment1+moment2+chord[..., None]*(p+q)/6.).sum(axis=1)
    rel = moment-area[:, None]*a[:, 0]
    wb = _cross(rel, a[:, 2]-a[:, 0])
    wc = _cross(a[:, 1]-a[:, 0], rel)
    weights = np.column_stack([area-wb-wc, wb, wc])/(np.pi*r*r)
    nodes, group = np.unique(indices.reshape(-1, 2), axis=0, return_inverse=True)
    w = np.bincount(group.ravel(), weights.ravel())
    if not (abs(w.sum()-1.) < 1.e-10 and w.min() > -1.e-10):
        raise ArithmeticError("disk mass or orientation failure")
    w = np.maximum(w, 0.)
    w /= w.sum()
    if np.linalg.norm(w@nodes-[fx, fy]) > 1.e-9:
        raise ArithmeticError("disk centroid failure")
    return nodes, w


def _matrix(n, x, y, r):
    if not r:
        idx, w = center_stencil(n, x, y)
        return csr_matrix((w.ravel(), idx.ravel(), np.arange(len(x)+1)*4), shape=(len(x), n*n))
    idx, vals, ptr = [], [], [0]
    for u, v in zip(x, y):
        ix, iy = int(np.floor(u)), int(np.floor(v))
        nodes, w = _disk(r, u-ix, v-iy)
        idx.append((iy+nodes[:, 1])*n+ix+nodes[:, 0])
        vals.append(w)
        ptr.append(ptr[-1]+len(w))
    return csr_matrix((np.concatenate(vals), np.concatenate(idx), ptr), shape=(len(x), n*n))


def _variation(z, step):
    """Lipschitz bound after removing one arbitrary plane per beam and method."""
    a, b = z[:, :-1, :-1], z[:, :-1, 1:]
    c, d = z[:, 1:, :-1], z[:, 1:, 1:]
    x = np.stack((b-a, d-c), axis=1).reshape(len(z), -1)/step
    y = np.stack((d-b, c-a), axis=1).reshape(len(z), -1)/step
    x -= .5*(x.min(axis=1)+x.max(axis=1))[:, None]
    y -= .5*(y.min(axis=1)+y.max(axis=1))[:, None]
    return np.hypot(x, y).max(axis=1)


def frame_offsets(grid, height_m, valid, centers_es_m, diameter_m, pairs, axis_m, *, kernel="disc"):
    """Same-frame, same-geometry multimetric table for disc averages or center points.

    height_m [method,row,col], valid same shape or one shared grid. Reject a
    beam if the full table rectangle plus its kernel touches a hole or border.
    """
    n, g = grid.n, grid.step_m
    z = np.ma.asarray(height_m, dtype=float).filled(np.nan)
    mask = np.ma.filled(valid, False)
    if z.ndim != 3 or z.shape[1:] != (n, n) or len(z) < 2:
        raise ValueError("expected [methods,n,n]")
    if mask.dtype.kind != "b" or mask.shape not in (z.shape, (n, n)):
        raise ValueError("expected common or method-specific boolean mask")
    good = np.isfinite(z) & mask
    if np.any(z[good] <= -grid.radius_m):
        raise ValueError("nonpositive radius")
    centers = np.asarray(centers_es_m, float)
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("invalid centers_es_m")
    ij = np.asarray(pairs)
    if (ij.ndim != 2 or ij.shape[1] != 2 or not len(ij) or ij.dtype.kind not in "iu"
            or (ij < 0).any() or (ij >= len(centers)).any() or (ij[:, 0] == ij[:, 1]).any()):
        raise ValueError("invalid pair list")
    d = np.asarray(diameter_m, float)
    if d.ndim == 0:
        d = np.full(len(centers), d.item())
    if (d.shape != (len(centers),) or not np.isfinite(d).all() or (d <= 0).any()
            or kernel not in ("disc", "center")):
        raise ValueError("invalid diameters or kernel")
    axis = np.asarray(axis_m, float)
    if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0.) or not axis[0] < 0. < axis[-1]):
        raise ValueError("one increasing axis bracketing zero required")
    values = np.full((len(centers), len(z), len(axis), len(axis)), np.nan)
    bias = np.full((len(centers), len(z)), np.inf)
    fp = np.full_like(bias, np.inf)
    h = np.diff(axis).max()
    es = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    tol = 1.e-9*max(1., np.sqrt(2.)*g)
    for k, p in enumerate(centers):
        r = .5*d[k] if kernel == "disc" else 0.
        lo = (p+axis[0]-r-tol)/g+n//2
        hi = (p+axis[-1]+r+tol)/g+n//2
        if np.min(lo) <= 0. or np.max(hi) >= n-1:
            continue
        x0, y0 = np.floor(lo).astype(int)
        x1, y1 = np.ceil(hi).astype(int)+1
        accepted = good[:, y0:y1, x0:x1].all(axis=(1, 2))
        if not accepted.any():
            continue
        chunk = z[accepted, y0:y1, x0:x1]
        lip = _variation(chunk, g)
        factor = min(h/np.sqrt(2.), h*h/(np.pi*r)) if r else h/np.sqrt(2.)
        bias[k, accepted] = lip*factor
        fp[k, accepted] = 1.e-9*(1.+abs(chunk).max(axis=(1, 2)))
        x, y = ((p+es)/g+n//2).T
        op = _matrix(n, x, y, r/g)
        table = op@z[accepted].reshape(accepted.sum(), -1).T
        values[k, accepted] = table.T.reshape(-1, len(axis), len(axis))
    i, j = ij.T
    error = bias[i]+bias[j]+fp[i]+fp[j]
    return dict(pred_m=values[j]-values[i], valid=np.isfinite(error), error_m=error,
                interpolation_m=bias[i]+bias[j], numerical_m=fp[i]+fp[j])
