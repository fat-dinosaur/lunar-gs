"""Post hoc 2x3 crossover at h=1/16. No changes to the original classification."""
from functools import lru_cache

import numpy as np

from grid import K, OP, xy, rays, save, out
from physics import hit
from projection import project, rows, before

N = 16
STEP = 2.**-15


@lru_cache(None)
def physical(q, b):
    u, v = rays(q)
    if not b:
        return hit(u, v)[-1].mean()
    nodes, weights = np.polynomial.hermite.hermgauss(12)
    jitter = np.sqrt(.6)*nodes/b
    x, y, _, yp = hit(u[:, None, None]+jitter[None, :, None], v[:, None, None]+jitter[None, None, :])
    if max(np.abs(x).max(), np.abs(y).max()) >= 2.:
        raise ValueError("Outside patch")
    return np.sum(yp*weights[:, None]*weights[None, :])/(np.pi*q*q)


def conics(base, b):
    ell = .3/b**2 if b else 0.
    xx, zz, yy = base.m
    a, c = xx+ell, yy+ell
    det = a*c-zz**2
    return a, zz, c, det


def candidates(base, u, v):
    # An axis-aligned bounding box for 8 sigmas, including the largest filter.
    a, _, c, _ = conics(base, 16)
    x, y = base.mu
    keep = (abs(u[:, None]-x) <= 8.*np.sqrt(a)) & (abs(v[:, None]-y) <= 8.*np.sqrt(c))
    lens = keep.sum(axis=1)
    rr, cc = np.nonzero(keep)
    ordinal = np.arange(len(rr))-(np.cumsum(lens)-lens)[rr]
    ids = np.zeros((len(u), lens.max()), dtype=int)
    ids[rr, ordinal] = cc
    return ids, np.arange(lens.max())[None, :] < lens[:, None]


def footprint(p, b, ids, u, v, differentiate):
    a, z, c, det = conics(p, b)
    dx, dy = p.mu[0][ids]-u[:, None], p.mu[1][ids]-v[:, None]
    wx = (c[ids]*dx-z[ids]*dy)/det[ids]
    wy = (a[ids]*dy-z[ids]*dx)/det[ids]
    rr = dx*wx+dy*wy
    alpha = OP*np.exp(-.5*rr)
    gain = np.sqrt(p.det/det)[ids]
    if not differentiate:
        return alpha, alpha*gain
    dxx, dz, dyy = p.center+p.shape
    xx, _, yy = p.m
    lprime = .5*((yy*dxx+xx*dyy-2*z*dz)/p.det-(c*dxx+a*dyy-2*z*dz)/det)
    da = alpha*(.5*dxx[ids]*wx**2+dz[ids]*wx*wy+.5*dyy[ids]*wy**2
                -p.dm[0][ids]*wx-p.dm[1][ids]*wy)
    return rr, alpha, da, alpha*gain, gain*(da+alpha*lprime[ids])


def compose(a, y, da=None):
    wt = a*np.column_stack((np.ones(len(a)), np.cumprod(1.-a[:, :-1], axis=1)))
    coverage, mass = rows(wt), rows(a)
    if coverage.max() >= .9999 or coverage.min() < .05:
        raise ValueError("Unexpected branch")
    m, plain = rows(wt*y)/coverage, rows(a*y)/mass
    if da is None:
        return np.array([m, plain])
    dw = wt*before(np.cumsum(-da/(1.-a), axis=1))
    dw += da*np.column_stack((np.ones(len(a)), np.cumprod(1.-a[:, :-1], axis=1)))
    return np.array([rows(dw*(y-m[:, None]))/coverage, rows(da*(y-plain[:, None]))/mass])


def replay(n, q, i, j):
    x, y = xy(n, i, j)
    rank = np.argsort(.6*x-.8*K*y)
    x, y = x[rank], y[rank]
    p = project(x, y, n, q, K, low=False, deriv=True)
    ends = [project(x, y, n, q, K+t, low=False) for t in (-STEP, STEP)]
    if any(np.diff(o.d).min() <= 0. for o in ends):
        raise ValueError("Unexpected ordering crossing")
    us, vs = rays(q)
    groups = {b: [] for b in (16, 32, 0)}
    for pos in range(0, q*q, 48):
        u, v = us[pos:pos+48], vs[pos:pos+48]
        ids, valid = candidates(p, u, v)
        labels = y[ids]
        for b, chunks in groups.items():
            rr, a, da, comp, dcomp = footprint(p, b, ids, u, v, True)
            gate = valid & (a >= 1./255.)
            keep = valid & (rr <= 64.)
            lo, hi = [footprint(o, b, ids, u, v, False) for o in ends]
            gated = compose(a*gate, labels, da*gate)
            smooth = compose(a*keep, labels, da*keep)
            mass = compose(comp*keep, labels, dcomp*keep)
            fd = (compose(hi[0]*keep, labels)-compose(lo[0]*keep, labels))/(2*STEP)
            fd_mass = (compose(hi[1]*keep, labels)-compose(lo[1]*keep, labels))/(2*STEP)
            chunks.append(np.vstack((gated, smooth, mass, abs(fd-smooth), abs(fd_mass-mass))))
    for b, chunks in groups.items():
        vals = np.hstack(chunks)
        o, u, soft, plain, aa, aa_plain = vals[:6].mean(axis=1)
        yield dict(q=q, b=b, ix=i, iy=j, gated=o, gated_plain=u,
                   smooth=soft, plain=plain, mass=aa, mass_plain=aa_plain,
                   physical=physical(q, b), err=float(vals[6:].max()))


if __name__ == "__main__":
    records = []
    for q in (16, 32):
        for i in range(4):
            for j in range(4):
                records.extend(replay(N, q, i, j))
        print("cross", q, len(records), flush=True)
    save(out()/"cross.csv", records)
