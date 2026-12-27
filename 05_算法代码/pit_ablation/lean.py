"""Standalone minimum-work paths for timing. Never construct an omnibus Design."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, vstack
from pit_forward import profile, reflectance
from pit_inverse import fit
from pit_inverse.optics import Frame, X, Y, HALF, SIDE, SIGMA, CUTOFF, check

METHODS = ("splat", "tangent", "transport", "ray_light", "height")


class Crop:
    """Four fixed samples per A pixel. No intersection or pose interpolation here."""
    def __init__(self, view):
        u, v = np.meshgrid(np.arange(28, 68), np.arange(28, 68))
        self.col, self.row = u.ravel(), v.ravel()
        self.u = (self.col[:, None]+[-.25, .25, -.25, .25]).ravel()
        self.v = (self.row[:, None]+[-.25, -.25, .25, .25]).ravel()
        self.n = len(self.col)
        self.pixel = np.repeat(np.arange(self.n), 4)
        self.view = view


def frames(pair, method):
    check(pair.epoch == "A" and method in METHODS, "A input only")
    cls = Frame if method in ("ray_light", "height") else Crop
    return tuple(cls(v) for v in pair.views)


def _csr(f, sub, j, values):
    return coo_matrix((values, (f.pixel[sub], j)), shape=(f.n, len(X))).tocsr()


@dataclass
class Part:
    frame: object
    sub: object
    j: object
    value: object
    p: np.ndarray
    q: np.ndarray
    kind: str

    def matrix(self, v, law):
        light = reflectance(self.p, self.q, v.sun, v.view, law)
        check(np.min(light) > .02 and np.isfinite(light).all(), "unlit element")
        if self.kind == "splat":
            return self.value.multiply(light).tocsr()
        if self.kind in ("ray_light", "height"):
            light = light[self.sub]
        return _csr(self.frame, self.sub, self.j, self.value*light)


def _hat(f, depth, shape):
    x, y, p, q = f.hits(depth, shape)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    check(min(i.min(), j.min()) >= -HALF and max(i.max(), j.max()) < HALF, "grid")
    a, b = x-i, y-j
    j = (j+HALF)*SIDE+i+HALF
    idx = np.concatenate([j, j+1, j+SIDE, j+SIDE+1])
    s = np.tile(np.arange(len(x)), 4)
    w = .25*np.concatenate([(1.-a)*(1.-b), a*(1.-b), (1.-a)*b, a*b])
    return Part(f, s, idx, w, p, q, "height")


def _footprint(f, uv, a, b, c, d, det):
    """Same summation order as the public A matrix, independent stencil storage."""
    rad = SIGMA*CUTOFF*np.stack([np.hypot(a, b), np.hypot(c, d)])
    lo = np.clip(np.ceil(2*(uv-rad-27.75)).astype(int), 0, 80)
    hi = np.clip(np.floor(2*(uv+rad-27.75)).astype(int)+1, 0, 80)
    nx, ny = hi-lo
    n = nx*ny
    j = np.repeat(np.arange(len(X)), n)
    k = np.arange(len(j))-(np.cumsum(n)-n)[j]
    ix, iy = lo[0, j]+k%nx[j], lo[1, j]+k//nx[j]
    sub = 4*(40*(iy//2)+ix//2)+2*(iy%2)+ix%2
    du, dv = f.u[sub]-uv[0, j], f.v[sub]-uv[1, j]
    dx = (d[j]*du-b[j]*dv)/det[j]
    dy = (a[j]*dv-c[j]*du)/det[j]
    h = (dx*dx+dy*dy)/(SIGMA*SIGMA)
    take = h <= CUTOFF**2
    j, sub, dx, dy = (v[take] for v in (j, sub, dx, dy))
    alpha = np.exp(-.5*h[take])
    total = np.bincount(sub, alpha, minlength=len(f.u))
    check(np.min(total) > 1.e-8 and np.isfinite(total).all(), "empty support")
    return sub, j, alpha/total[sub]/4., dx, dy


def prepare(f, depth, shape, method):
    if method == "height":
        return _hat(f, depth, shape)
    z, p, q, uv, a, b, c, d, az, det = Frame.jets(f, depth, shape)
    s, j, w, dx, dy = _footprint(f, uv, a, b, c, d, det)
    if method == "splat":
        return Part(f, None, None, _csr(f, s, j, w), p, q, method)
    if method == "ray_light":
        _, _, p, q = f.hits(depth, shape)
    else:
        x, y = X[j]+dx, Y[j]+dy
        if method == "transport":
            err = profile(x, y, depth, shape)[0]-(z[j]+p[j]*dx+q[j]*dy)
            x -= ((d*az[0]-b*az[1])/det)[j]*err
            y -= ((a*az[1]-c*az[0])/det)[j]*err
        else:
            check(method == "tangent", "unexpected model")
        _, p, q = profile(x, y, depth, shape)
    return Part(f, s, j, w, p, q, method)


def matrix(parts, pair):
    return vstack([p.matrix(v, pair.law) for p, v in zip(parts, pair.views, strict=True)]).tocsr()


def batch_inputs(batch):
    check(len(batch) == 24 and all(p.epoch == "A" and fit.same_geometry(batch[0], p)
                                   for p in batch), "A batch")
    cells = {}
    for i, p in enumerate(batch):
        key = (p.law, tuple((tuple(v.sun), tuple(v.view)) for v in p.views))
        cells.setdefault(key, []).append(i)
    check(len(cells) == 4 and all(len(q) == 6 for q in cells.values()), "matched cells")
    return list(cells.values())


def standalone(batch, method):
    t0 = perf_counter()
    cells = batch_inputs(batch)
    ti = perf_counter()
    fr = frames(batch[0], method)
    tf = perf_counter()
    obs = np.column_stack([fit.pixels(fr, p) for p in batch])
    losses = np.empty((len(fit.DEPTH), len(batch)))
    timing = np.zeros(5)
    timing[0] = ti-t0+perf_counter()-tf
    timing[4] = tf-ti
    for i, depth in enumerate(fit.DEPTH):
        t = perf_counter()
        ops = [prepare(f, depth, batch[0].shape, method) for f in fr]
        timing[1] += perf_counter()-t
        for ids in cells:
            t = perf_counter()
            a = matrix(ops, batch[ids[0]])
            timing[2] += perf_counter()-t
            t = perf_counter()
            losses[i, ids] = fit.solve(a, obs[:, ids])["loss"]
            timing[3] += perf_counter()-t
    depth, k, _ = fit.minimize(fit.DEPTH, losses)
    return depth, k, losses, [perf_counter()-t0, *timing]
