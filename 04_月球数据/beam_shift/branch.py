"""Joint extrema of a signed pair of MAEs on a triangular translation table."""
import numpy as np


def mesh(axis):
    """Two NW-SE triangles per offset cell. Vertex IDs index flattened arrays."""
    n = len(axis)
    v = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    ids = np.vstack((v[:, None]+[0, 1, n+1], v[:, None]+[0, n+1, n]))
    return np.stack((axis[ids % n], axis[ids//n]), axis=-1), ids


def split(a):
    """Children are ordered corner 0, 1, 2 and medial triangle."""
    u, v, w = a[:, 0], a[:, 1], a[:, 2]
    x, y, z = .5*(u+v), .5*(v+w), .5*(w+u)
    return np.stack((u, x, z, x, v, y, z, y, w, x, y, z), axis=1).reshape(-1, 3, *a.shape[2:])


def _refine(xy, r, weight):
    """Cut the largest weighted kink if well-conditioned. Otherwise bisect all sides."""
    p, n = np.maximum(r.max(axis=1), 0.), np.maximum(-r.min(axis=1), 0.)
    benefit = (2.*p*n/np.where(p+n > 0., p+n, 1.))*weight[None, :, None]
    benefit = benefit.reshape(len(xy), -1)
    out_xy, out_r, owner = [], [], []
    basis = np.eye(3)
    for i, gain in enumerate(benefit):
        j = int(gain.argmax())
        cut = False
        if gain[j] > 1.e-13 and (np.count_nonzero(gain) <= 8 or gain[j] >= .25*gain.sum()):
            z = r[i].reshape(3, -1)[:, j]
            a = int(np.argmax(z) if np.count_nonzero(z > 0.) == 1 else np.argmin(z))
            b, c = (a+1)%3, (a+2)%3
            u, v = z[a]/(z[a]-z[b]), z[a]/(z[a]-z[c])
            x = (1.-u)*basis[a]+u*basis[b]
            y = (1.-v)*basis[a]+v*basis[c]
            parts = [[basis[a], x, y]]
            if z[b] != 0.:
                parts.append([x, basis[b], basis[c]])
            if z[c] != 0.:
                parts.append([x, basis[c], y])
            coeff = np.array(parts)
            child = coeff@xy[i]
            edges = child[:, [1, 2, 0]]-child
            area = abs(edges[:, 0, 0]*edges[:, 1, 1]-edges[:, 0, 1]*edges[:, 1, 0])
            if (area > 1.e-5*_dot(edges, edges).max(axis=1)).all():
                out_xy.append(child)
                out_r.append(np.einsum("tij,jek->tiek", coeff, r[i]))
                owner.extend([i]*len(parts))
                cut = True
        if not cut:
            out_xy.append(split(xy[i:i+1]))
            out_r.append(split(r[i:i+1]))
            owner.extend([i]*4)
    return np.concatenate(out_xy), np.concatenate(out_r), np.asarray(owner)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _norm(a):
    return np.hypot(a[..., 0], a[..., 1])


def _bary(xy, p):
    d = p-xy[:, :1]
    b = xy[:, 1:2]-xy[:, :1]
    c = xy[:, 2:3]-xy[:, :1]
    det = b[..., 0]*c[..., 1]-b[..., 1]*c[..., 0]
    if (det == 0.).any():
        raise ArithmeticError("degenerate translation triangle")
    u = (d[..., 0]*c[..., 1]-d[..., 1]*c[..., 0])/det
    v = (b[..., 0]*d[..., 1]-b[..., 1]*d[..., 0])/det
    return np.stack((1.-u-v, u, v), axis=-1)


def _clip(xy, radius):
    """Keep a triangle unless its closest point is provably outside the disk."""
    if radius is None:
        return np.ones(len(xy), bool)
    d = xy[:, [1, 2, 0]]-xy
    s = np.clip(-_dot(xy, d)/_dot(d, d), 0., 1.)
    nearest = np.min(_norm(xy+s[..., None]*d), axis=1)
    inside = (_bary(xy, np.zeros((len(xy), 1, 2)))[:, 0] >= -1.e-12).all(axis=1)
    return inside | (nearest <= radius+1.e-12*(1.+radius))


def _support(xy, f, radius):
    """Affine extrema on triangle intersected with disk, plus feasible barycentric witnesses."""
    if radius is None:
        idx = np.column_stack((f.argmin(axis=1), f.argmax(axis=1)))
        return np.take_along_axis(f, idx, axis=1), np.eye(3)[idx]
    # An extremum is a vertex, an edge/circle crossing, or an interior
    # stationary point on the circular boundary in +/- gradient direction.
    d = xy[:, [1, 2, 0]]-xy
    length2 = _dot(d, d)
    pos = -_dot(xy, d)/length2
    closest = xy+pos[..., None]*d
    shift = np.sqrt(np.maximum(0., (radius**2-_dot(closest, closest))/length2))
    ends = [xy+np.clip(t, 0., 1.)[..., None]*d for t in (pos-shift, pos+shift)]
    b, c = xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]
    g, h = f[:, 1]-f[:, 0], f[:, 2]-f[:, 0]
    normal = np.column_stack((c[:, 1]*g-b[:, 1]*h, b[:, 0]*h-c[:, 0]*g))
    arc = radius*normal/np.maximum(_norm(normal)[:, None], 1.e-300)
    arc = arc[:, None]
    candidates = np.concatenate((xy, *ends, arc, -arc, np.zeros_like(arc)), axis=1)
    weights = _bary(xy, candidates)
    ok = ((_norm(candidates) <= radius+1.e-11*(1.+radius))
          & (weights.min(axis=-1) >= -1.e-10))
    if not ok.any(axis=1).all():
        raise ArithmeticError("no feasible witness on retained disk triangle")
    vals = _dot(weights, f[:, None])
    idx = np.column_stack((np.argmin(np.where(ok, vals, np.inf), axis=1),
                           np.argmax(np.where(ok, vals, -np.inf), axis=1)))
    bary = weights[np.arange(len(xy))[:, None], idx]
    # Independent dual outer bound. For ANY vector eta, the maximum of a
    # linear interpolant over triangle intersect disk is at most
    # max_vertex(f - eta dot vertex) + radius * norm(eta).
    # Try zero, the gradient, and nonnegative multiples of the radial
    # direction at the witness where two dual vertex values coincide.
    sign = np.array([-1., 1.])
    chosen = candidates[np.arange(len(xy))[:, None], idx]
    direction = chosen/np.maximum(_norm(chosen)[..., None], 1.e-300)
    denom = np.einsum("tki,tji->tkj", direction, d)
    target = f[:, None, :]*sign[None, :, None]
    num = target[:, :, [1, 2, 0]]-target
    scale = np.divide(num, denom, out=np.zeros_like(num), where=abs(denom) > 1.e-15)
    eta = direction[:, :, None]*np.maximum(scale, 0.)[..., None]
    det = b[:, 0]*c[:, 1]-b[:, 1]*c[:, 0]
    grad = normal/det[:, None]
    grad = grad[:, None, None, :]*sign[None, :, None, None]
    eta = np.concatenate((eta, grad, np.zeros_like(grad)), axis=2)
    proj = np.einsum("tkci,tji->tkcj", eta, xy)
    support = (target[:, :, None]-proj).max(axis=-1)+radius*_norm(eta)
    rounding = 1.e-14*(1.+abs(proj).max(axis=-1)+radius*_norm(eta))
    return sign*(support+rounding).min(axis=-1), bary


def _evaluate(xy, residual, weight, radius):
    # Shape [triangles, vertices, edges, (baseline,candidate)].
    scores = (abs(residual[..., 0])-abs(residual[..., 1]))@weight
    bounds, bary = _support(xy, scores, radius)
    p = np.maximum(residual.max(axis=1), 0.)
    n = np.maximum(-residual.min(axis=1), 0.)
    jensen = 2.*p*n/np.where(p+n > 0., p+n, 1.)
    # Difference of Jensen defects also vanishes for identical or opposite residuals.
    a, b = residual[..., 0], residual[..., 1]
    coupled = 2.*np.minimum(abs(a-b).max(axis=1), abs(a+b).max(axis=1))
    gap = np.einsum("tem,e->tm", np.minimum(jensen, coupled[..., None]), weight)
    bounds += gap*[-1., 1.]
    witness = np.einsum("tij,tjk->tik", bary, xy)
    values = np.einsum("tij,tjek->tiek", bary, residual)
    loss = (abs(values[..., 0])-abs(values[..., 1]))@weight
    return bounds, witness, loss


def solve(triangles, ids, residual, weight, radius, tolerance, budget, replay=None):
    """Bound one independently moving group. Keep all leaves, even when budget expires.

    Split indices are relative to the entire current frontier in deterministic
    order. Replay checks coverage without running the priority heuristic.
    """
    active = _clip(triangles, radius)
    xy = triangles[active]
    r = residual[ids[active]]
    depth = np.zeros(len(xy), dtype=int)
    bounds, poses, scores = _evaluate(xy, r, weight, radius)
    trace = []
    used = 0
    low, high = np.inf, -np.inf
    eps = 2.e-10*(1.+float(np.max(abs(r))))
    while True:
        k, l = np.unravel_index(np.argmin(scores), scores.shape)
        if scores[k, l] < low:
            low, xmin = scores[k, l], poses[k, l]
        k, l = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[k, l] > high:
            high, xmax = scores[k, l], poses[k, l]
        need = np.maximum(low-bounds[:, 0], bounds[:, 1]-high)+eps
        if replay is not None:
            if len(trace) == len(replay):
                break
            select = np.asarray(replay[len(trace)])
            if (select.ndim != 1 or select.dtype.kind not in "iu" or not len(select)
                    or len(np.unique(select)) != len(select) or (select < 0).any()
                    or (select >= len(xy)).any() or used+len(select) > budget):
                raise ValueError("invalid coverage trace")
        else:
            eligible = np.flatnonzero((need > tolerance) & (depth < 28))
            count = min(budget-used, len(eligible), 24)
            if count <= 0:
                break
            select = eligible[np.argsort(-need[eligible], kind="stable")[:count]]
        trace.append(select.tolist())
        used += len(select)
        keep = np.ones(len(xy), bool)
        keep[select] = False
        child, child_r, owner = _refine(xy[select], r[select], weight)
        use = _clip(child, radius)
        child = child[use]
        child_r = child_r[use]
        if not len(child) or (depth[select] >= 28).any():
            raise ArithmeticError("invalid refinement")
        br, poses, scores = _evaluate(child, child_r, weight, radius)
        depth = np.r_[depth[keep], depth[select][owner[use]]+1]
        xy = np.concatenate((xy[keep], child))
        r = np.concatenate((r[keep], child_r))
        bounds = np.concatenate((bounds[keep], br))
    outer = np.array([min(low, bounds[:, 0].min())-eps, max(high, bounds[:, 1].max())+eps])
    shifts = np.stack([xmin, xmax])
    if radius is not None:
        shifts *= np.minimum(1., radius/np.maximum(_norm(shifts), 1.e-300))[:, None]
    shifts = np.clip(shifts, triangles.min(), triangles.max())
    return dict(outer_m=outer, shifts_es_m=shifts, splits=used, leaves=len(xy), trace=trace,
                stop="tolerance" if need.max() <= tolerance else "budget" if used >= budget else "depth")
