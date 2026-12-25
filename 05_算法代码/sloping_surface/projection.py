"""Independent FP64 single-layer reference, local slope and ordered transmittance."""
from types import SimpleNamespace as Obj

import numpy as np

from grid import U, V, F, H, R, K, Z0, B, G, OP, STEPS, code, rays, xy
from physics import hit

GATE = 1./255.


def outer(a, b):
    x, y = a
    i, j = b
    return np.array([x*i, .5*(x*j+y*i), y*j])


def project(x, y, n, q, k, low=True, normal=False, deriv=False):
    z = Z0+k*y
    d, h = R*H+V*x-U*z, U*x+V*z
    a, b = h/d, y/d
    if d.min() <= .2 or max(abs(a).max(), abs(b).max()) >= 1.3*4.5/F:
        raise ValueError("Unexpected clamp")
    s2, t2 = (1.25/n)**2, (.1/n)**2
    scale = F/d
    mu = F*np.array([h, y])/(d+1.e-7)
    jx = scale*np.array([U-V*a, -V*b])
    jy = np.array([0.*scale, scale])
    jz = scale*np.array([V+U*a, U*b])
    jt = jy+k*jz
    f = np.hypot(1., k)
    jn = (jz-k*jy)/f if normal else jz
    m = s2*(outer(jx, jx)+outer(jt, jt))+t2*outer(jn, jn)
    if low:
        m[0] += .3/q**2
        m[2] += .3/q**2
    xx, zz, yy = m
    det = xx*yy-zz*zz
    if det.min() <= 0.:
        raise ArithmeticError("Invalid projected conic")
    mid = .5*(xx+yy)
    radius = np.ceil(3.*np.sqrt(mid*q*q+np.sqrt(np.maximum(.1, (mid**2-det)*q**4))))
    child = q*mu+(9*q-1)*.5
    start = np.maximum(0, np.trunc((child-radius)/16.))
    end = np.minimum(np.ceil(9*q/16.), np.trunc((child+radius+15.)/16.))
    data = Obj(d=d, mu=mu, m=m, det=det, radius=radius, start=start, end=end)
    if deriv:
        # Differentiate the camera Jacobian at the moving centre first.
        rel = U*y/d
        dr = rel*np.array([a, b])+np.array([V*y/d, 0.*y])
        dx = rel*jx-V*scale*dr
        dy = rel*jy
        dz = rel*jz+U*scale*dr
        dt = dy+k*dz
        dn = (dz-k*dy)/f if normal else dz
        data.center = 2.*s2*(outer(dx, jx)+outer(dt, jt))+2.*t2*outer(dn, jn)
        data.shape = 2.*s2*outer(jz, jt)
        if normal:
            data.shape += 2.*t2*outer(-jy/f-k*jn/f**2, jn)
        data.dm = (np.array([F*V*y, 0.*y])+mu*(U*y))/(d+1.e-7)
    return data


def contract(m, ids, wx, wy):
    a, b, c = m
    return .5*wx*wx*a[ids]+wx*wy*b[ids]+.5*wy*wy*c[ids]


def select(x, y, u, v, q, n, projs):
    # Bound the exact active ellipse of every requested endpoint. Under
    # the gate, Mahalanobis radius < 3. The radius ceiling is conservative.
    center = projs[0].mu
    bound = np.maximum.reduce([np.max(abs(p.mu-center), axis=0)+p.radius/q for p in projs])
    sx, sy, _, _ = hit(u, v)
    rr = (3.*1.25/n)**2
    ray, pt = [], []
    for j in range(0, len(u), 96):
        def col(a):
            return a[j:j+96, None]
        box = (abs(col(u)-center[0]) <= bound) & (abs(col(v)-center[1]) <= bound)
        surface = (col(sx)-x)**2+(col(sy)-y)**2 <= rr
        a, b = np.nonzero(box | surface)
        ray.append(j+a)
        pt.append(b)
    row, ids = np.concatenate(ray), np.concatenate(pt)
    count = np.bincount(row, minlength=len(u))
    offset = np.arange(len(row))-(np.cumsum(count)-count)[row]
    buf = np.full((len(u), count.max()), -1, dtype=int)
    buf[row, offset] = ids
    # Keep geometric validity distinct from padding.
    return np.maximum(buf, 0), buf >= 0


def before(values):
    return np.column_stack((np.zeros(len(values)), values[:, :-1]))


def rows(values):
    return values.sum(axis=1)


def order(data, x, y, ids, keep, alpha, key, derivs=None):
    # Padded sentinel -1 occurs only in stored IDs. Filter by true support before sorting.
    lengths = keep.sum(axis=1)
    rank = np.argsort(np.where(keep, key, np.inf), axis=1, kind="stable")[:, :lengths.max()]
    valid = np.arange(rank.shape[1])[None, :] < lengths[:, None]

    def take(a):
        return np.take_along_axis(a, rank, axis=1)
    idx = take(ids)
    a = np.where(valid, take(alpha), 0.)
    t = np.cumprod(1.-a, axis=1)
    proceed = t >= .0001
    early = np.any(valid & ~proceed, axis=1)
    valid = valid & proceed
    a = np.where(valid, np.minimum(.99, a), 0.)
    t = np.cumprod(1.-a, axis=1)
    prefix = np.column_stack((np.ones(len(ids)), t[:, :-1]))
    wt = prefix*a
    total, mass = rows(wt), rows(a)
    if min(total.min(), mass.min()) <= 0:
        raise ArithmeticError("Missing normalized weights")
    pos = y[idx]
    mo, mu = rows(wt*pos)/total, rows(a*pos)/mass
    keys = take(key)
    gaps = np.where(valid[:, 1:], np.diff(keys, axis=1), np.inf)
    res = Obj(ids=np.where(valid, idx, -1), A=total, T=t[:, -1], U=mass, mo=mo, mu=mu,
              early=early, gap=gaps.min(axis=1), cut=data.cut, cap=data.cap, kept=valid.sum(axis=1))
    if derivs is None:
        return res

    def slope(da):
        da = np.where(valid, take(da), 0.)
        local = da*prefix
        front = wt*before(np.cumsum(-da/(1.-a), axis=1))
        direct = rows(local*(pos-mo[:, None]))/total
        indirect = rows(front*(pos-mo[:, None]))/total
        return Obj(ordered=direct+indirect, plain=rows(da*(pos-mu[:, None]))/mass,
                   local=direct, front=indirect, cover=rows(local+front), dw=local+front)

    res.parts = [slope(d) for d in derivs]
    res.encoded = rows(wt*code(idx))
    res.signal = rows(wt*(.5+G*pos))+B*res.T
    res.direct_c = rows(res.parts[0].dw*(.5+G*pos-B))
    controls = []
    for gradient in (G, -G, 0.):
        c = .5+gradient*pos
        mean = rows(wt*c)/total
        d = rows(res.parts[0].dw*(c-mean[:, None]))/total
        controls.append(np.max(abs(d-gradient*res.parts[0].ordered)))
    res.control = max(controls)
    return res


def trace(p, x, y, ids, valid, u, v, tile, deriv=False, peak=False):
    dx, dy = p.mu[0][ids]-u[:, None], p.mu[1][ids]-v[:, None]
    xx, zz, yy = p.m
    wx = (yy[ids]*dx-zz[ids]*dy)/p.det[ids]
    wy = (xx[ids]*dy-zz[ids]*dx)/p.det[ids]
    alpha = OP*np.exp(-.5*(dx*wx+dy*wy))
    nearby = valid & (alpha >= GATE)
    present = nearby.copy()
    for m in (0, 1):
        present &= (tile[m] >= p.start[m][ids]) & (tile[m] < p.end[m][ids])
    info = Obj(cut=(nearby & ~present).sum(axis=1), cap=((alpha >= .99) & present).sum(axis=1))
    derivs = None
    if deriv:
        da = alpha*(contract(p.center, ids, wx, wy)-wx*p.dm[0][ids]-wy*p.dm[1][ids])
        db = alpha*contract(p.shape, ids, wx, wy)
        dxx, dzz, dyy = p.center+p.shape
        loss = .5*(yy*dxx-2*zz*dzz+xx*dyy)/p.det
        derivs = [da+db, da, db, da+db-alpha*loss[ids]]
    key = p.d[ids]
    result = order(info, x, y, ids, present, alpha, key, derivs)
    if peak:
        # Peak of a 3D Gaussian restricted to each ray. Ignore the common depth offset.
        sx, sy, _, _ = hit(u, v)
        rx, ry, rz = V+U*u/F, v/F, -U+V*u/F
        numerator = (x[ids]-sx[:, None])*rx[:, None]+(y[ids]-sy[:, None])*ry[:, None]
        denominator = rx**2+ry**2+(1.25/.1)**2*(rz-K*ry)**2
        pk = numerator/denominator[:, None]
        result.peak = order(info, x, y, ids, present, alpha, pk, derivs[:1])
        result.reverse = order(info, x, y, ids, present, alpha, -key, derivs[:1])
    return result


def surface(x, y, n, u, v, ids, valid):
    xp, yp, dx, dy = hit(u, v)
    xx, yy = x[ids]-xp[:, None], y[ids]-yp[:, None]
    s2 = (1.25/n)**2
    a = OP*np.exp(-.5*(xx**2+yy**2)/s2)
    a = np.where(valid & (a >= GATE), a, 0.)
    da = a*(xx*dx[:, None]+yy*dy[:, None])/s2
    m = rows(a*y[ids])/rows(a)
    return rows(da*(y[ids]-m[:, None]))/rows(a)


def uncertainty(a, b):
    def pad(x):
        return np.pad(x, ((0, 0), (0, max(a.ids.shape[1], b.ids.shape[1])-x.shape[1])), constant_values=-1)
    return (pad(a.ids) != pad(b.ids)).any(axis=1)


def unsafe(a):
    return a.early | (a.cap > 0) | (a.gap <= 1e-12) | (a.A < .05)
