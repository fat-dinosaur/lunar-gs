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


def _resolve(pair, data, peaks, reverse, hide=True):
    _, y, x, _, v, u, dx, dy, weights = data
    d, m, k, value = peaks
    g = SLOPES[k]
    hh, ww = pair.left.shape
    back = np.rint(x-d[:, 0]).astype(int)
    lr = ((back >= 0) & (abs(reverse[y, np.clip(back, 0, ww-1)]-d[:, 0]) <= 1.))
    old_ok = lr & (abs(pair.old[y, x]-d[:, 0]) <= 1.2) & (value[:, 0] >= .68)
    secure = lr & (((value[:, 0] >= .72) & (value[:, 0]-value[:, 1] >= .12)) | old_ok)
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
        if j == 0 and hide:
            ok = secure[:, None] & (sample >= 0) & (sample < ww)
            z = np.broadcast_to(d[:, 0, None], v.shape)
            np.maximum.at(fg, (v[ok], rr[ok]), z[ok])
            layer = ok & (z >= fg[v, rr]-1.)
            optical = -np.log1p(-_opacity(value[:, :1]))*w
            np.add.at(power, (v[layer], rr[layer]), optical[layer])
        r, deriv, valid = _horizontal(pair.right, ur, v)
        t = np.where(fg[v, rr] > d[:, j, None]+1.5, np.exp(-power[v, rr]), 1.)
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
    return dict(d=depth_map, state=state, audit=mask, slope=slope, support=weight,
                old_tried=int(np.isfinite(pair.old[y, x]).sum()), anchors=int(seed.sum()),
                anis=int(np.sum(accepted & ~iso)), occlusion=vis[idx, mode])


def vab(pair):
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
    return dict(vab=_vote(pair, data, peaks, with_fg),
                clear=_vote(pair, data, peaks, without),
                seed=_vote(pair, data, peaks, with_fg, False),
                iso=_vote(pair, data, reduced, _resolve(pair, data, reduced, rev)),
                patch=_vote(pair, smaller, patch, _resolve(pair, smaller, patch, rev, False),
                            False))
