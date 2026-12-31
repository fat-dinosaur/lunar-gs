"""R398. From fixed calibrated stereo to complete, reloadable Gaussian fields.

Rectified pair, same principal point, positive disparity in [2,18] pixels.
All fitting and rendering uses single-threaded CPU arrays. No truth input.
"""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation

if __package__:
    from . import field
else:
    import field


@dataclass(frozen=True)
class Pair:
    left: np.ndarray
    right: np.ndarray
    old: np.ndarray
    f: float
    B: float
    cx: float
    cy: float

    def validate(self):
        if (min(self.f, self.B) <= 0 or not np.isfinite([self.f, self.B, self.cx, self.cy]).all()
                or self.left.ndim != 2 or min(self.left.shape) < 9
                or self.old.shape != self.left.shape or self.right.shape != self.left.shape):
            raise ValueError("rectified pair expected")
        for image in (self.left, self.right):
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("need finite linear gray [0,1]")
        if np.any(~np.isnan(self.old) & ((self.old < 2) | (self.old > 18))):
            raise ValueError("old disparity outside supported domain")

    @property
    def k(self):
        return self.f*self.B

    @property
    def known(self):
        return np.isfinite(self.old)

    def xyz(self, u, v, d):
        return np.column_stack((u-self.cx, v-self.cy, np.full_like(u, self.f, dtype=float)))*(
            self.B/d[:, None])


def interpolation(old):
    """Row-linear, 2D Delaunay, and Euclidean nearest, never use true void masks."""
    valid = np.isfinite(old)
    if not valid.any():
        return {tag: old.copy() for tag in ("nearest", "row", "linear")}
    y, x = np.indices(old.shape)
    ref = nd.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    nearest = old[tuple(ref)]
    row = nearest.copy()
    for i in range(len(old)):
        at = np.flatnonzero(valid[i])
        if len(at):
            row[i] = np.interp(x[i], at, old[i, at])
    linear = nearest.copy()
    if valid.sum() >= 3:
        try:
            mesh = LinearNDInterpolator(np.c_[x[valid], y[valid]], old[valid])
            z = mesh(x[~valid], y[~valid])
            linear[~valid] = np.where(np.isfinite(z), z, nearest[~valid])
        except QhullError:
            pass
    return dict(nearest=nearest, row=row, linear=np.clip(linear, 2., 18.))


def lift(pair, disparity, slope, radii, residual):
    """Lift a positive covariance factor in (u,v,d) to three physical axes.

    slope is the conditional disparity gradient. residual is the conditional
    disparity support width, not a standard error of a depth measurement.
    """
    y, x = np.nonzero(np.isfinite(disparity))
    if not len(x):
        return None
    d = disparity[y, x]
    if d.min() < 2.-1e-8 or d.max() > 18.+1e-8:
        raise ValueError("candidate outside calibrated search")
    xyz = pair.xyz(x, y, d)
    z = xyz[:, 2]
    factor = np.zeros((len(x), 3, 3))
    if radii.ndim == 4:
        factor[:, :2, :2] = np.linalg.cholesky(radii[y, x])
    else:
        factor[:, 0, 0], factor[:, 1, 1] = radii[y, x].T
    factor[:, 2, :2] = np.einsum("ni,nij->nj", slope[y, x], factor[:, :2, :2])
    factor[:, 2, 2] = residual[y, x]
    if np.any(factor.diagonal(axis1=1, axis2=2) <= 0):
        raise ValueError("positive support required")
    inverse = np.zeros_like(factor)
    inverse[:, 0, 0] = inverse[:, 1, 1] = z/pair.f
    inverse[:, :, 2] = -xyz/d[:, None]
    axes, scale, _ = np.linalg.svd(inverse @ factor)
    axes[:, :, 2] *= np.sign(np.linalg.det(axes))[:, None]
    state = dict(xyz=xyz, scale=scale,
                 quat=Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]],
                 gray=pair.left[y, x].astype(float), alpha=np.full(len(x), .96),
                 id=(y*pair.left.shape[1]+x).astype(np.int64),
                 parent=np.full(len(x), -1, np.int64),
                 born=(~pair.known[y, x]).astype(np.int64))
    field.validate(state)
    return state


def dump(state):
    if state is None:
        return None
    field.validate(state)
    buf = BytesIO()
    np.savez(buf, **{k: state[k] for k in field.KEYS})
    return buf.getvalue()


def reload_field(blob):
    return None if blob is None else field.read(BytesIO(blob))


def project(pair, state, eye):
    """Return projected centres and unfiltered pixel covariances."""
    xyz = state["xyz"]
    z = xyz[:, 2]
    dirs = (xyz[:, :2]-np.array([pair.B*eye, 0.]))/z[:, None]
    uv = pair.f*dirs+[pair.cx, pair.cy]
    jac = np.zeros((len(z), 2, 3))
    jac[:, 0, 0] = jac[:, 1, 1] = 1.
    jac[:, :, 2] = -dirs
    jac *= (pair.f/z)[:, None, None]
    cov = field.covariance(state["quat"], state["scale"])
    return uv, jac @ cov @ jac.transpose(0, 2, 1)


def render(pair, state, eye):
    """First-order splats, front-to-back on each pixel. No scene-dependent cache."""
    h, w = pair.left.shape
    if state is None:
        return np.zeros((h, w)), np.zeros((h, w)), np.full((h, w), np.nan)
    uv, cov = project(pair, state, eye)
    cov += .125**2*np.eye(2)
    sig = np.sqrt(cov.diagonal(axis1=1, axis2=2))
    span = np.ceil(3*sig.max(axis=0)).astype(int)
    if np.any(span > 24):
        raise ValueError("oversized support in this prototype")
    ids, pixels, weights = [], [], []
    inv = np.linalg.inv(cov)
    px, py = np.rint(uv).astype(int).T
    for dx in range(-span[0], span[0]+1):
        for dy in range(-span[1], span[1]+1):
            x, y = px+dx, py+dy
            a, b = x-uv[:, 0], y-uv[:, 1]
            q = a*a*inv[:, 0, 0]+2*a*b*inv[:, 0, 1]+b*b*inv[:, 1, 1]
            used = (q <= 9.) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            take = np.flatnonzero(used)
            if len(take):
                ids.append(take)
                pixels.append((w*y[used]+x[used]).astype(np.int64))
                weights.append(state["alpha"][used]*np.exp(-.5*q[used]))
    if not ids:
        return render(pair, None, eye)
    idx, p, a = map(np.concatenate, (ids, pixels, weights))
    order = np.lexsort((state["id"][idx], state["xyz"][idx, 2], p))
    p, idx, a = p[order], idx[order], a[order]
    # Per-pixel segmented products avoid cancellation of long global log sums.
    start = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    slot = np.arange(len(p))-np.repeat(start, np.diff(np.r_[start, len(p)]))
    weight = np.empty_like(a)
    trans = np.ones(h*w)
    for k in range(int(slot.max())+1):
        take = slot == k
        here = p[take]
        weight[take] = trans[here]*a[take]
        trans[here] *= 1-a[take]
    alpha = 1.-trans
    image = np.bincount(p, weights=weight*state["gray"][idx], minlength=h*w)
    depth = np.bincount(p, weights=weight*state["xyz"][idx, 2], minlength=h*w)
    z = np.divide(depth, alpha, out=np.full_like(depth, np.nan), where=alpha >= .5)
    return image.reshape(h, w), alpha.reshape(h, w), z.reshape(h, w)


def _horizontal(img, u, v):
    h, w = img.shape
    i = np.floor(u).astype(int)
    lo = np.clip(i, 0, w-2)
    a = img[v, lo]
    grad = img[v, lo+1]-a
    return a+(u-i)*grad, grad, (i >= 0) & (i+1 < w)


def _ncc(l, r, g, mask, weights):
    """Score all support shapes by batched moments, return (B,M,D)."""
    def reduce(value):
        return (weights @ (value*mask))/mass
    mass = weights @ mask+1e-13
    ml, mr, mg = reduce(l), reduce(r), reduce(g)
    vl = np.maximum(0., reduce(l*l)-ml*ml)
    vr = np.maximum(0., reduce(r*r)-mr*mr)
    corr = (reduce(l*r)-ml*mr)/np.sqrt((vl+1e-4)*(vr+1e-4))
    info = reduce(g*g)-mg*mg-(reduce(g*l)-ml*mg)**2/(vl+1e-8/mass)
    return corr, info, mass/weights.sum(axis=2, keepdims=True)


def _reciprocal(left, right):
    best = np.full(left.shape, -2.)
    sel = np.zeros_like(best)
    def mean(a):
        return nd.uniform_filter(a, 7, mode="constant")
    for d in range(2, 19):
        back = np.zeros_like(best)
        back[:, :-d] = left[:, d:]
        valid = np.zeros_like(best)
        valid[:, :-d] = 1.
        mass = mean(valid)+1e-13
        x, y = mean(back)/mass, mean(right*valid)/mass
        vx = np.maximum(mean(back**2)/mass-x*x, 0.)
        vy = np.maximum(mean(right**2*valid)/mass-y*y, 0.)
        cost = (mean(back*right)/mass-x*y)/np.sqrt((vx+1e-4)*(vy+1e-4))
        improve = (cost > best) & (mass >= .5) & (valid > 0)
        sel[improve], best[improve] = d, cost[improve]
    return sel


SLOPES = np.array([[0., 0.], [.25, 0.], [-.25, 0.], [0., .25], [0., -.25]])


def _patches(pair, patch):
    rows, cols = np.mgrid[4:len(pair.left)-4:2, 4:pair.left.shape[1]-4:2]
    y, x = rows.ravel(), cols.ravel()
    p = np.arange(-4, 5)
    dx, dy = np.meshgrid(p, p)
    dx, dy = dx.ravel(), dy.ravel()
    v, u = y[:, None]+dy, x[:, None]+dx
    gy, gx = np.gradient(pair.left)
    box = lambda q: nd.uniform_filter(q, 3)[y, x]
    ang = .5*np.arctan2(2*box(gx*gy), box(gx*gx-gy*gy))
    n = np.stack((np.cos(ang), np.sin(ang)), axis=1)
    normal = n @ np.stack((dx, dy))
    along = n @ np.stack((dy, -dx))
    iso = np.broadcast_to(np.exp(-.5*(dx*dx+dy*dy)/2.2**2), normal.shape)
    if patch:
        weights = (iso*((abs(dx) <= 3) & (abs(dy) <= 3)))[:, None]
    else:
        weights = np.stack([iso]+[np.exp(-.5*((normal-t)**2+(along/3)**2))
                                  for t in (0., 1., -1.)], axis=1)
    return rows.shape, y, x, n, v, u, dx, dy, weights


def _volumes(pair, data):
    _, y, _, _, v, u, dx, dy, weights = data
    vals = np.arange(2., 19.)
    costs = np.full((len(y), weights.shape[1], 17), -2.)
    orient = np.zeros_like(costs, dtype=np.int8)
    for start in range(0, len(y), 96):
        s = slice(start, start+96)
        l = pair.left[v[s], u[s]][:, :, None]
        for k, grad in enumerate(SLOPES):
            ur = (u[s]-grad[0]*dx-grad[1]*dy)[:, :, None]-vals
            r, g, valid = _horizontal(pair.right, ur, v[s, :, None])
            score, info, coverage = _ncc(l, r, g, valid.astype(float), weights[s])
            change = (score > costs[s]) & (coverage > .75) & (info >= .0002)
            orient[s][change] = k
            np.copyto(costs[s], score, where=change)
    return costs, orient


def _peaks(bank):
    costs, orient = bank
    shapes = costs.argmax(axis=1)
    label = np.arange(len(costs))
    best = costs.max(axis=1)
    remain = best.copy()
    trials = []
    for _ in range(3):
        i = remain.argmax(axis=1)
        m = shapes[label, i]
        top = remain[label, i]
        low, high = best[label, np.maximum(i-1, 0)], best[label, np.minimum(i+1, 16)]
        den = 2*top-low-high
        use = (i > 0) & (i < 16) & (low > -1) & (high > -1) & (den > 1e-6)
        shift = .5*(high-low)/np.maximum(den, 1e-6)
        d = 2+i+np.where(use, np.clip(shift, -.5, .5), 0.)
        trials.append((d, m, orient[label, m, i], np.where(top >= .60, top, -2.)))
        remain[np.abs(i[:, None]-np.arange(17)) < 2] = -2.
    return tuple(np.stack(x, axis=1) for x in zip(*trials))


def _opacity(score):
    return np.clip(.55+.825*(score-.60), .55, .88)


def _resolve(pair, data, peaks, reverse, hide=True, shadow=None, strict=False):
    _, y, x, _, v, u, dx, dy, weights = data
    d, m, k, value = peaks
    g = SLOPES[k]
    hh, ww = pair.left.shape
    back = np.rint(x-d[:, 0]).astype(int)
    lr = ((back >= 0) & (reverse[y, np.clip(back, 0, ww-1)] > 0)
          & (abs(reverse[y, np.clip(back, 0, ww-1)]-d[:, 0]) <= 1.))
    old_ok = lr & (abs(pair.old[y, x]-d[:, 0]) <= 1.2) & (value[:, 0] >= .68)
    secure = lr & (((value[:, 0] >= .72) & (value[:, 0]-value[:, 1] >= .12)) | old_ok)
    if strict or shadow is not None:
        secure = lr & (value[:, 0] >= .72) & (value[:, 0]-value[:, 1] >= .12)
    fg = np.full((hh, ww), -np.inf)
    power = np.zeros((hh, ww))
    quality = np.full_like(value, -2.)
    vis = np.zeros_like(value)
    idx = np.arange(len(y))
    for j in range(3):
        ur = u-d[:, j, None]-g[:, j, 0, None]*dx-g[:, j, 1, None]*dy
        w = weights[idx, m[:, j]]
        sample = np.rint(ur).astype(int)
        rr = np.clip(sample, 0, ww-1)
        if j == 0 and hide and shadow is None:
            ok = secure[:, None] & (sample >= 0) & (sample < ww)
            z = np.broadcast_to(d[:, 0, None], v.shape)
            np.maximum.at(fg, (v[ok], rr[ok]), z[ok])
            layer = ok & (z >= fg[v, rr]-1.)
            optical = -np.log1p(-_opacity(value[:, :1]))*w
            np.add.at(power, (v[layer], rr[layer]), optical[layer])
        r, deriv, valid = _horizontal(pair.right, ur, v)
        t = np.where(fg[v, rr] > d[:, j, None]+1.5, np.exp(-power[v, rr]), 1.)
        if shadow is not None:
            t = shadow(ur, v, d[:, j, None])
        corr, info, coverage = _ncc(pair.left[v, u, None], r[..., None],
                                    deriv[..., None], (valid*t)[..., None], w[:, None])
        vis[:, j] = coverage[:, 0, 0]
        ok = ((value[:, j] >= .60) & (vis[:, j] >= .40) & (info[:, 0, 0] >= .0002)
              & (corr[:, 0, 0] >= .65))
        quality[ok, j] = corr[ok, 0, 0]
    return quality, secure & (quality[:, 0] >= .65), old_ok, vis


def _vote(pair, data, peaks, resolved, spread=True):
    shape, y, x, normal = data[:4]
    d, m, k, _ = peaks
    quality, seed, old_ok, vis = resolved
    g = SLOPES[k]
    weight = seed.astype(float)
    mode = np.zeros(len(x), int)
    grid = np.arange(len(x)).reshape(shape)
    idx = np.arange(len(x))
    if spread:
        for _ in range(5):
            loss = np.where(quality >= .65, 1.-quality, 1e6)
            power = np.zeros(len(x))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)):
                jj = np.roll(grid, (dr, dc), (0, 1)).ravel()
                du, dv = x-x[jj], y-y[jj]
                ok = ((abs(du) <= 2) & (abs(dv) <= 2) &
                      (abs(pair.left[y, x]-pair.left[y[jj], x[jj]]) <= .20))
                support = weight[jj]*ok
                grad = g[jj, mode[jj]]
                vote = d[jj, mode[jj]]+du*grad[:, 0]+dv*grad[:, 1]
                loss += .25*support[:, None]*np.minimum(abs(d-vote[:, None]), 1.5)
                power = np.maximum(power, .85*support)
            best = loss.argmin(axis=1)
            margin = np.partition(loss, 1, axis=1)[:, 1]-loss[idx, best]
            take = (~seed) & (power >= .25) & (margin >= .1) & (quality[idx, best] >= .65)
            weight = np.where(seed, 1., np.where(take, power, 0.))
            mode = np.where(take, best, 0)

    depth_map = np.full(pair.left.shape, np.nan)
    accepted = weight > 0.
    depth_map[y[accepted], x[accepted]] = d[accepted, mode[accepted]]
    mask = np.full(pair.left.shape, False)
    mask[y, x] = old_ok
    # The shifted windows determine evidence. All rendered means stay on grid.
    iso = m[idx, mode] == 0
    footprint = 9*np.eye(2)-8*normal[:, :, None]*normal[:, None, :]
    footprint[iso] = 2.2**2*np.eye(2)
    angle = g[idx, mode]
    a = np.linalg.det(footprint)/footprint[:, 1, 1]
    rho = .995
    band = np.sqrt(a*(1-rho*rho))*(1-angle[:, 0])/rho
    scale = np.zeros((*pair.left.shape, 2, 2))
    slope = np.zeros((*pair.left.shape, 2))
    residual = np.zeros_like(depth_map)
    scale[y, x], slope[y, x], residual[y, x] = footprint, angle, band
    state = lift(pair, depth_map, slope, scale, residual)
    if state is not None:
        state["alpha"] = _opacity(quality[idx, mode][accepted])
        state["born"][:] = 1
    alpha = np.zeros_like(depth_map)
    alpha[y, x] = _opacity(quality[idx, mode])
    return dict(d=depth_map, state=state, audit=mask, slope=slope, support=weight, A=scale,
                alpha=alpha,
                old_tried=int(np.isfinite(pair.old[y, x]).sum()), anchors=int(seed.sum()),
                anis=int(np.sum(accepted & ~iso)), occlusion=vis[idx, mode])


def vab(pair, augmented=False):
    """Return all prespecified branches from the same photometric bank."""
    pair.validate()
    rev = _reciprocal(pair.left, pair.right)
    data = _patches(pair, False)
    bank = _volumes(pair, data)
    peaks = _peaks(bank)
    with_fg = _resolve(pair, data, peaks, rev)
    without = _resolve(pair, data, peaks, rev, hide=False)
    reduced = _peaks(tuple(x[:, :1] for x in bank))
    smaller = _patches(pair, True)
    patch = _peaks(_volumes(pair, smaller))
    original = dict(vab=_vote(pair, data, peaks, with_fg),
                clear=_vote(pair, data, peaks, without),
                seed=_vote(pair, data, peaks, with_fg, False),
                iso=_vote(pair, data, reduced, _resolve(pair, data, reduced, rev)),
                patch=_vote(pair, smaller, patch, _resolve(pair, smaller, patch, rev, False),
                            False))
    if not augmented:
        return original
    newer, worlds = _second(pair, data, peaks, rev)
    return {**original, **newer}, worlds


def _small(g):
    scale = np.linalg.norm(g, axis=1)
    axis = g/np.maximum(scale[:, None], 1e-8)
    axis[scale < 1e-8, 0] = 1.
    across = np.minimum(.90, .35/np.maximum(scale, .35))
    return (1.21*np.eye(2)+(across**2-1.21)[:, None, None]*axis[:, :, None]*axis[:, None, :])


def _band(A, g):
    a = np.linalg.det(A)/A[:, 1, 1]
    return np.sqrt(a*(1-.995**2))*(1-g[:, 0])/.995


def _shrink(pair, y, x, d, a, alpha):
    """Successive PSD rank-one reductions above the floor .35^2 I."""
    a = a.copy()
    h, w = pair.left.shape
    for di in range(-4, 5):
        for dj in range(-4, 5):
            r2 = di*di+dj*dj
            if not 0 < r2 <= 16:
                continue
            v, u = y+dj, x+di
            ok = (v >= 0) & (v < h) & (u >= 0) & (u < w)
            idx = np.flatnonzero(ok)
            idx = idx[d[idx] > pair.old[v[idx], u[idx]]+.5]
            if not len(idx):
                continue
            n = np.array([di, dj])/np.sqrt(r2)
            basis = a[idx]-.35**2*np.eye(2)
            b = basis @ n
            q = b @ n
            bound = r2/(2*np.log(alpha[idx]/.03))-.125**2-.35**2
            t = np.clip((q-bound)/np.maximum(q, 1e-12), 0., 1.)/np.maximum(q, 1e-12)
            a[idx] -= t[:, None, None]*b[:, :, None]*b[:, None, :]
    return a


class Shadow:
    """Continuous right footprints indexed by integer bins for this pair only.

    A bin lists all ellipses which could cover any subpixel in its interval.
    No sample interpolation or previously generated scene data are needed.
    """
    def __init__(self, shape, x, y, d, g, a, alpha, band, screen=False):
        self.h, self.w = shape
        self.d = d
        self.opacity = -np.log1p(-alpha)
        if screen:
            sy2 = a[:, 1, 1]
            k = (1.-g[:, 0])*a[:, 0, 1]/sy2-g[:, 1]
            var = a[:, 0, 0]-a[:, 0, 1]**2/sy2
            cond = var*((1.-g[:, 0])/.995)**2
        else:
            warp = np.broadcast_to(np.eye(2), (len(d), 2, 2)).copy()
            warp[:, 0, :] -= g
            cov = warp @ a @ warp.transpose(0, 2, 1)
            cov[:, 0, 0] += band**2
            sy2 = cov[:, 1, 1]
            k = cov[:, 0, 1]/sy2
            cond = np.linalg.det(cov)/sy2
        self.layers = []
        for dy in range(-4, 5):
            ids = np.flatnonzero((dy*dy <= 9*sy2) & (y+dy >= 0) & (y+dy < self.h))
            if not len(ids):
                continue
            mu = x[ids]-d[ids]+dy*k[ids]
            q = dy*dy/sy2[ids]
            radius = np.sqrt(np.maximum(0., (9.-q)*cond[ids]))
            lo = np.maximum(0, np.floor(mu-radius).astype(int))
            hi = np.minimum(self.w-1, np.floor(mu+radius).astype(int))
            count = np.maximum(0, hi-lo+1)
            key = np.repeat((y[ids]+dy)*self.w+lo, count)
            key += np.arange(len(key))-np.repeat(np.cumsum(count)-count, count)
            ii = np.repeat(np.arange(len(ids)), count)
            if len(ii):
                self.layers.append((key, ids[ii], mu[ii], q[ii], 1/cond[ids[ii]]))
        if not self.layers:
            return
        p, src, mu, q, inv = (np.concatenate(a) for a in zip(*self.layers))
        order = np.argsort(p, kind="stable")
        p = p[order]
        rank = np.arange(len(p))-np.repeat(np.flatnonzero(np.r_[True, p[1:] != p[:-1]]),
                                          np.unique(p, return_counts=True)[1])
        self.table = np.full((self.w*self.h, rank.max()+1), -1, int)
        self.table[p, rank] = order
        self.params = src, mu, q, inv

    def __call__(self, u, v, depth):
        value = np.ones(u.size)
        if not self.layers:
            return value.reshape(u.shape)
        x = u.ravel()
        p = (np.broadcast_to(v, u.shape).ravel()*self.w
             +np.clip(np.floor(x).astype(int), 0, self.w-1))
        test = np.broadcast_to(depth, u.shape).ravel()
        src, mu, q, inv = self.params
        for start in range(0, len(p), 16384):
            sl = slice(start, start+16384)
            rows = self.table[p[sl]]
            take, col = np.nonzero((rows >= 0) & (self.d[src[rows]] > test[sl, None]+1.5))
            if not len(take):
                continue
            ii = rows[take, col]
            power = q[ii]+(x[sl][take]-mu[ii])**2*inv[ii]
            keep = power <= 9.
            atten = self.opacity[src[ii[keep]]]*np.exp(-.5*power[keep])
            value[sl] = np.exp(-np.bincount(take[keep], weights=atten, minlength=len(rows)))
        return value.reshape(u.shape)


def _new_shadow(pair, data, peaks, rev, plane=False, screen=False):
    _, y, x, *_ = data
    d, _, k, values = peaks
    first = d[:, 0]
    xr = np.rint(x-first).astype(int)
    take = ((xr >= 0) & (abs(rev[y, np.maximum(0, xr)]-first) <= 1.)
            & (values[:, 0] >= .72) & (values[:, 0]-values[:, 1] >= .12))
    g = SLOPES[k[take, 0]]
    a = _small(g)
    alpha = _opacity(values[take, 0])
    ids = take & ~pair.known[y, x]
    free = ~pair.known[y[take], x[take]]
    a[free] = _shrink(pair, y[ids], x[ids], first[ids], a[free], alpha[free])
    return Shadow(pair.left.shape, x[take], y[take], first[take], g, a, alpha,
                  _band(a, g)*float(not plane), screen=screen)


def _compact(pair, xmap, cut=True, wide=False):
    h, w = pair.left.shape
    d = np.where(pair.known, pair.old, xmap["d"])
    y, x = np.nonzero(~pair.known & np.isfinite(d))
    slope = xmap["slope"].copy()
    slope[pair.known] = 0.
    a = np.broadcast_to(.285**2*np.eye(2), (h, w, 2, 2)).copy()
    alpha = np.full_like(d, .96)
    alpha[y, x] = xmap["alpha"][y, x]
    g = slope[y, x]
    A = xmap["A"][y, x] if wide else _small(g)
    if cut:
        A = _shrink(pair, y, x, d[y, x], A, alpha[y, x])
    a[y, x] = A
    band = np.full_like(d, .04)
    band[y, x] = _band(A, g)
    state = lift(pair, d, slope, a, band)
    if state is not None:
        state["alpha"] = alpha[np.isfinite(d)]
    return dict(d=d, state=state, slope=slope)


def _second(pair, data, peaks, rev):
    output, worlds = {}, []
    for plane in (False, True):
        shade = _new_shadow(pair, data, peaks, rev, plane)
        rated = _resolve(pair, data, peaks, rev, shadow=shade)
        selected = _vote(pair, data, peaks, rated)
        if plane:
            output["v2plane"] = _compact(pair, selected)
        else:
            output["v2"] = _compact(pair, selected)
            output["v2small"] = _compact(pair, selected, cut=False)
            output["v2wide"] = _compact(pair, selected, cut=False, wide=True)
        worlds.append((selected, shade))
    worlds.append((_vote(pair, data, peaks, _resolve(pair, data, peaks, rev,
                                                     hide=False, strict=True)), None))
    simpler = _new_shadow(pair, data, peaks, rev, screen=True)
    simple_score = _resolve(pair, data, peaks, rev, shadow=simpler)
    worlds.append((_vote(pair, data, peaks, simple_score), simpler))
    return output, worlds


def _flat_gradient(d):
    pair = []
    for axis in (1, 0):
        a, b = np.roll(d, -1, axis), np.roll(d, 1, axis)
        take = np.isfinite(a+b+d) & (abs(a-d) <= .6) & (abs(b-d) <= .6)
        step = np.where(take, (a-b)*.5, 0.)
        if axis == 1:
            step[:, [0, -1]] = 0.
        else:
            step[[0, -1], :] = 0.
        pair.append(step)
    return np.stack(pair, axis=-1)


def _pack(pair, d, slope=None, depth_width=None, wide=False):
    if slope is None:
        slope = _flat_gradient(d)
    slope = slope.copy()
    slope[pair.known] = 0.
    if depth_width is None:
        depth_width = np.full_like(d, .04)
    depth_width = depth_width.copy()
    depth_width[pair.known] = .04
    size = np.full((*d.shape, 2), .285)
    if wide:
        dist = (nd.distance_transform_edt(~pair.known) if pair.known.any()
                else np.full(d.shape, 10.))
        # Keep the filtered left footprint strictly inside the nearest old ray.
        limit = np.sqrt(np.maximum(.285**2, (dist/3.05)**2-.125**2))
        size = np.minimum(limit[..., None], .52/(1+2*abs(slope)))
        size[pair.known] = .285
    return dict(d=d, state=lift(pair, d, slope, size, depth_width), slope=slope)


def _normal_eq(dist, dx, dy, weight, fallback):
    mass = weight.sum(1)
    w = weight/np.maximum(mass[:, None], 1e-12)
    u, v, m = [(w*z).sum(1) for z in (dx, dy, dist)]
    du, dv, dm = dx-u[:, None], dy-v[:, None], dist-m[:, None]
    xx = (w*du*du).sum(1)+.12
    xy = (w*du*dv).sum(1)
    yy = (w*dv*dv).sum(1)+.12
    rx = (w*dm*du).sum(1)
    ry = (w*dm*dv).sum(1)
    det = xx*yy-xy*xy
    sx = np.clip((yy*rx-xy*ry)/det, -.45, .45)
    sy = np.clip((xx*ry-xy*rx)/det, -.50, .50)
    loc = np.clip(m-u*sx-v*sy, 2., 18.)
    good = mass >= .35
    return np.where(good, loc, fallback), np.where(good, sx, 0.), np.where(good, sy, 0.)


def _witness(pair, first, raw, raw_score, surface, shade, use_group):
    """Condition a local paired-ray cloud on each proposal, then compete.

    All hypotheses see identical left/right masks, illumination parameters
    and anchor availability. No label, reference or evaluation mask is used.
    """
    y, x = np.nonzero(~pair.known)
    target = pair.old.copy()
    support = np.zeros_like(target, bool)
    tilt = np.zeros((*target.shape, 2))
    depth_width = np.full_like(target, .04)
    sources = np.full_like(target, -1, dtype=int)
    plane = interpolation(pair.old)["linear"]
    anchor = raw if not np.isfinite(plane).any() else plane
    filled = np.isfinite(surface["d"])
    ext = raw
    if use_group and filled.any():
        iy, ix = nd.distance_transform_edt(~filled, return_distances=False, return_indices=True)
        vy, vx = np.indices(filled.shape)
        ext = np.clip(surface["d"][iy, ix] + np.clip(
            (vx-ix)*surface["slope"][iy, ix, 0]+(vy-iy)*surface["slope"][iy, ix, 1],
            -1., 1.), 2., 18.)
    py, px = np.mgrid[-4:5, -4:5]
    ox, oy = px.ravel(), py.ravel()
    dx, dy = np.tile(ox, 2), np.tile(oy, 2)
    yy, xx = pair.left.shape
    for j in range(0, len(x), 256):
        u, v = x[j:j+256], y[j:j+256]
        U, V = u[:, None]+ox, v[:, None]+oy
        valid = (U >= 0) & (U < xx) & (V >= 0) & (V < yy)
        U = np.clip(U, 0, xx-1)
        V = np.clip(V, 0, yy-1)
        left = pair.left[V, U]
        base = np.exp(-(ox*ox+oy*oy)/12.-abs(left-pair.left[v, u, None])/.18)*valid
        seed = first[v, u]
        a = raw[V, U]
        b = np.nan_to_num(surface["d"][V, U], nan=0.)
        observations = np.concatenate((a, b), axis=1)
        reliability = np.concatenate((base*np.minimum(raw_score[V, U]*4, 1.),
                                      base*filled[V, U]*float(use_group)), axis=1)
        best = np.full_like(seed, np.inf)
        chosen = seed.copy()
        slopes = np.zeros((len(u), 2))
        widths = np.full_like(seed, .04)
        accepted = np.zeros(len(u), bool)
        index = np.zeros_like(u)
        for mode, origin in enumerate([seed, raw[v, u], ext[v, u], anchor[v, u], seed]):
            if mode == 2 and not use_group:
                continue
            alpha = reliability/(1+((observations-origin[:, None])/.80)**4)
            d, sx, sy = _normal_eq(observations, dx, dy, alpha, origin)
            trend = d[:, None]+sx[:, None]*dx+sy[:, None]*dy
            weight = alpha/(1+((observations-trend)/.25)**2)
            d, sx, sy = _normal_eq(observations, dx, dy, weight, origin)
            if mode == 4:
                d = origin
            mass = weight.sum(axis=1)
            effective = mass**2/np.maximum(1e-12, (weight*weight).sum(1))
            residual = observations-(d[:, None]+sx[:, None]*dx+sy[:, None]*dy)
            sd = np.sqrt((weight*residual**2).sum(1)/np.maximum(mass, 1e-12))
            local = d[:, None]+sx[:, None]*ox+sy[:, None]*oy
            ur = u[:, None]+ox-local
            r, deriv, inside = _horizontal(pair.right, ur, V)
            tau = shade(ur, V, local) if shade else np.ones_like(ur)
            corr, info, fraction = _ncc(left[..., None], r[..., None], deriv[..., None],
                                         (tau*inside)[..., None], base[:, None, :])
            corr, info, fraction = (q[:, 0, 0] for q in (corr, info, fraction))
            w = tau*base*inside
            # Unnormalized contrast is an additional cue only for the specified
            # common linear intensity convention. Clamp residuals at 12% gray.
            photo = (w*np.minimum(abs(r-left), .12)).sum(1)/np.maximum(w.sum(1), 1e-12)
            evidence = ((fraction >= .45) & (info >= 1.e-4) & (corr >= .50)
                        & (effective >= 4.) & (mass > .7) & (ur[:, 40] >= 0.)
                        & (tau[:, 40] > .20))
            cost = ((1-corr)*.15 + photo + .02*np.minimum(sd, .5)
                    + .03*(1.-fraction) - .003*np.minimum(np.log1p(mass), 3.)
                    + .002*np.minimum(abs(d-seed), 1.))
            better = evidence & (cost < best-1e-9)
            best[better] = cost[better]
            chosen[better] = d[better]
            slopes[better] = np.column_stack((sx, sy))[better]
            widths[better] = np.clip(sd[better], .04, .42)
            accepted |= better
            index[better] = mode
        target[v, u] = chosen
        tilt[v, u] = slopes
        sources[v, u] = np.where(accepted, index, 5)
        depth_width[v, u] = widths
        support[v, u] = accepted
    return target, tilt, depth_width, support, sources


def group(pair, first, raw, raw_score, surface, shade, use_group=True, pin=False, sparse=False):
    d, tilt, widths, support, sources = _witness(pair, first, raw, raw_score, surface,
                                                 shade, use_group)
    if sparse:
        d[~pair.known & ~support] = np.nan
    out = _pack(pair, d, tilt, widths, not pin)
    out.update(measured=support, source=sources, widths=widths)
    return out


def candidates(pair, matcher):
    """Primary composite method plus declared ablations. matcher returns
    (dense disparity, accept mask, confidence). All measurements are local.
    """
    pair.validate()
    def stereo(old):
        return matcher(pair.left, pair.right, old, pair.f, pair.B, pair.cx, pair.cy)
    args = (pair.f, pair.B, pair.cx, pair.cy)
    absent = np.full_like(pair.left, np.nan, dtype=float)
    naked = Pair(pair.left, pair.right, absent, *args)
    first, accept, quality = stereo(pair.old)
    raw, _, score = stereo(absent)
    out = {"old": _pack(pair, pair.old)}
    for name, d in interpolation(pair.old).items():
        out[name] = _pack(pair, d)
    out["classic"] = _pack(pair, first)
    out["classic"]["quality"] = quality
    out["classic_free"] = _pack(pair, np.where(pair.known, pair.old, raw), _flat_gradient(raw))
    out["classic_cut"] = _pack(pair, np.where(accept, first, np.nan))
    original, choices = vab(pair, True)
    out.update(original)
    surf, shade = choices[0]
    main = group(pair, first, raw, score, surf, shade)
    out["group"] = main
    out["group_open"] = group(pair, first, raw, score, *choices[2])
    out["group_screen"] = group(pair, first, raw, score, *choices[3])
    out["group_plane"] = group(pair, first, raw, score, *choices[1])
    out["group_local"] = group(pair, first, raw, score, surf, shade, use_group=False)
    out["pin"] = _pack(pair, main["d"], main["slope"], main["widths"])
    out["group_sparse"] = _pack(pair, np.where(pair.known | main["measured"], main["d"], np.nan),
                                main["slope"], main["widths"], True)
    if pair.known.any():
        _, no_old = vab(naked, True)
        out["group_no_old"] = group(naked, raw, raw, score, *no_old[0])
    else:
        out["group_no_old"] = main
    return out


def reconstruct(left, right, old, f, B, cx, cy, matcher, *, sparse=True):
    """Fresh initialization, not a change to a supplied 3-D scene.

    Provide a calibration-compatible callable such as R398/opponent/classical.
    Empty results are explicit. No artificial point is added to an empty field.
    """
    if old is None:
        old = np.full_like(left, np.nan, dtype=float)
    pair = Pair(np.asarray(left, float), np.asarray(right, float), np.asarray(old, float),
                float(f), float(B), float(cx), float(cy))
    pair.validate()
    def solve(values):
        return matcher(pair.left, pair.right, values, pair.f, pair.B, pair.cx, pair.cy)
    first, _, _ = solve(pair.old)
    raw, _, score = solve(np.full_like(pair.old, np.nan))
    data = _patches(pair, False)
    peaks = _peaks(_volumes(pair, data))
    rev = _reciprocal(pair.left, pair.right)
    shadow = _new_shadow(pair, data, peaks, rev)
    accepted = _vote(pair, data, peaks, _resolve(pair, data, peaks, rev, shadow=shadow))
    result = group(pair, first, raw, score, accepted, shadow, sparse=sparse)
    return dump(result["state"]), result["source"]


def reconstruct_local(left, right, old, f, B, cx, cy, matcher):
    """Compact diagnostic (none_pin), frozen only after the first two trials.

    Omits both the foreground visibility table and the second source of
    witnesses. All prior-only positions are tagged 5, including any fallback
    returned by the supplied matcher in regions with no signal.
    """
    blank = np.full_like(left, np.nan, dtype=float)
    pair = Pair(np.asarray(left, float), np.asarray(right, float),
                blank if old is None else np.asarray(old, float),
                float(f), float(B), float(cx), float(cy))
    pair.validate()
    first, _, _ = matcher(pair.left, pair.right, pair.old, pair.f, pair.B, pair.cx, pair.cy)
    raw, _, score = matcher(pair.left, pair.right, blank, pair.f, pair.B, pair.cx, pair.cy)
    result = group(pair, first, raw, score, {"d": blank}, None, use_group=False, pin=True)
    return dump(result["state"]), result["source"]
