"""R404. Independent implementation of the research discussion's ARC-LR proposal."""
import numpy as np
from scipy.ndimage import generic_filter

if __package__:
    from .repair84 import Choice
else:
    from repair84 import Choice


FEET = ((2, 2), (1, 3), (3, 1))


def bank(p, depth):
    """For each pixel and candidate find the best support and horizontal image information."""
    h, w = p.left.shape
    shape = h, w, depth.shape[-1]
    rho = np.full(shape, -2.)
    info = np.zeros(shape)
    offset = np.ones(shape)
    footprint = np.zeros(shape, dtype=np.uint8)
    y, x = np.indices((h, w))
    for slot, (rx, ry) in enumerate(FEET):
        for sx, sy in ((0, 0), (.25, 0), (-.25, 0), (0, .25), (0, -.25)):
            total = np.zeros((9, *shape))
            for j in range(-ry, ry+1):
                for i in range(-rx, rx+1):
                    v, u = y+j, x+i
                    inside = (v >= 0) & (v < h) & (u >= 0) & (u < w)
                    row = np.clip(v, 0, h-1)
                    left = p.left[row, np.clip(u, 0, w-1)][..., None]
                    col = u[..., None]-depth-(sx*i+sy*j)
                    valid = (inside[..., None] & (col >= 0) & (col < w-1))
                    lo = np.clip(np.floor(col).astype(int), 0, w-2)
                    a = p.right[row[..., None], lo]
                    gradient = p.right[row[..., None], lo+1]-a
                    right = a + (col-lo)*gradient
                    lv, rv, gv = left*valid, right*valid, gradient*valid
                    for arr, term in zip(total, (valid, lv, rv, gv, lv*lv, rv*rv,
                                                 gv*gv, lv*rv, lv*gv)):
                        arr += term
            n = total[0]
            ml, mr, mg, ll, rr, gg, lr, lg = total[1:]/np.maximum(1., n)
            vl, vr = np.maximum(ll-ml*ml, 0.), np.maximum(rr-mr*mr, 0.)
            corr = (lr-ml*mr)/np.sqrt((vl+.0001)*(vr+.0001))
            better = (n >= .75*(2*rx+1)*(2*ry+1)) & (corr > rho)
            ip = np.maximum(0., gg-mg*mg-(lg-ml*mg)**2/(vl+1.e-8))
            footprint[better] = slot
            for dst, src in zip((rho, info, offset), (corr, ip, abs(ml-mr))):
                dst[better] = src[better]
    return rho, info, offset, footprint


def label(cost):
    total = np.zeros_like(cost)
    for axis in (0, 1):
        for step in (-1, 1):
            path = cost.swapaxes(0, axis)[::step]
            out = total.swapaxes(0, axis)[::step]
            last = path[0]
            out[0] += last
            for i in range(1, len(path)):
                diff = last-last.min(axis=-1, keepdims=True)
                edge = np.minimum(.18, diff)
                edge[:, 1:] = np.minimum(edge[:, 1:], diff[:, :-1]+.04)
                edge[:, :-1] = np.minimum(edge[:, :-1], diff[:, 1:]+.04)
                last = path[i]+edge
                out[i] += last
    return total.argmin(axis=-1)


def shifts(diagonal):
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if not (i or j) or (not diagonal and i*j):
                continue
            a = tuple(slice(max(t, 0), min(t, 0) or None) for t in (i, j))
            b = tuple(slice(max(-t, 0), min(-t, 0) or None) for t in (i, j))
            yield a, b


def propagate(image, d, seed):
    value = seed.astype(float)
    links = [(a, b, (abs(d[a]-d[b]) <= 1.2) & (abs(image[a]-image[b]) <= .15))
             for a, b in shifts(False)]
    for _ in range(6):
        new = value.copy()
        for dst, src, ok in links:
            np.maximum(new[dst], .85*value[src]*ok, out=new[dst])
        value = new
    return value


def arc(p, *, probes=False, evidence_at=None):
    p.validate()
    old, mask = p.old, p.known
    y, x = np.indices(old.shape)
    w = old.shape[1]
    if w <= 18:
        raise ValueError("width must cover disparity search")
    labels = np.arange(2, 19)
    rho, info, offset, feet = bank(p, labels.astype(float))
    cost = 1.-np.where(offset <= .18, np.maximum(rho, 0.), 0.)
    inv = np.ones_like(cost)
    for ell, d in enumerate(labels):
        inv[:, :-d, ell] = cost[:, d:, ell]
    best = label(cost)
    backward = labels[label(inv)]
    corr = rho[y, x, best]
    lo = rho[y, x, np.maximum(0, best-1)]
    hi = rho[y, x, np.minimum(16, best+1)]
    den = 2*corr-lo-hi
    dc = labels[best]+np.where((best > 0) & (best < 16) & (den > 1.e-6),
                               np.clip(.5*(hi-lo)/np.maximum(den, 1.e-6), -.5, .5), 0.)
    col = np.clip(np.rint(x-dc).astype(int), 0, w-1)
    close = abs(dc-backward[y, col]) <= .75
    other = np.where(abs(dc[..., None]-labels) >= 2., rho, 0.).max(axis=-1)
    gap = corr-np.maximum(0., other)
    md, ip = offset[y, x, best], info[y, x, best]
    strong = close & (md <= .18) & (ip >= .0002)
    seed = strong & (corr >= .72) & (gap >= .10)
    depth = np.where(mask, old, 2.)
    before, _, bias, prevfeet = (a[..., 0] for a in bank(p, depth[..., None]))
    owners = np.full_like(dc, -np.inf)
    np.maximum.at(owners, (y[seed], col[seed]), dc[seed])
    target = np.clip(np.rint(x-depth).astype(int), 0, w-1)
    owner = owners[y, target]
    collision = np.isfinite(owner) & (abs(owner-depth) >= 1.5)
    support = propagate(p.left, dc, seed)
    defense = propagate(p.left, old, mask & seed & (abs(dc-old) <= 1.))
    path = (gap < .08) & (support >= .35) & (defense < .10)
    neighbor = np.zeros_like(mask)
    for a, b in shifts(True):
        neighbor[a] |= close[b] & (abs(dc[a]-dc[b]) <= 1.2)
    valid = mask & (abs(dc-old) >= .35) & strong & (corr >= .68)
    direct = (corr-before >= .12) | (before < .50) | ((bias > .25) & (md <= .15))
    accept = valid & (direct | ((collision | path) & neighbor))
    # Additional old-only comparator. Medians ignore missing anchors, excluding the center.
    footprint = np.ones((5, 5), dtype=bool)
    footprint[2, 2] = False

    def median(a):
        v = a[np.isfinite(a)]
        return np.median(v) if len(v) >= 3 else np.nan

    local = generic_filter(old, median, footprint=footprint, mode="constant", cval=np.nan)
    odd = mask & (abs(local-old) >= 1.)
    alt = np.where(odd, local, depth)
    alt_corr = bank(p, alt[..., None])[0][..., 0]
    choices = dict(arc=Choice(dc, accept), arc_lr=Choice(dc, mask & close),
                   arc_photo=Choice(dc, valid & direct),
                   smooth=Choice(alt, odd & (alt_corr-before >= .12)))
    # The second proposal keeps the original basins, reciprocity and seed map.
    refined, rc, ip2, delta, visible = refine(p, dc, feet[y, x, best], False)
    _, ro, _, delta0, available = refine(p, depth, prevfeet, True)
    avail = available & (before > -2.) & ~(depth < owner-1.)
    strict = (mask & close & visible & (abs(dc-old) >= .25) & (abs(refined-old) >= .25)
              & (rc >= .68) & (delta <= .18) & (ip2 >= .0002))
    first = avail & ((rc-ro >= .10) | (ro < .50) | ((delta0 > .25) & (delta <= .15)))
    ext, ref = evidence(p.left, seed, dc, ip2 >= .0002)
    second = ((np.isfinite(owner) & (old > owner+1.5)) |
              ((gap < .08) & (ext >= .35) & (abs(refined-ref) <= 1.) & (abs(old-ref) >= 1.5)))
    rewrite = strict & (first | (second & neighbor))
    choices.update(arc2=Choice(refined, rewrite), arc2_raw=Choice(dc, rewrite),
                   arc2_guard=Choice(refined, rewrite & avail & (x >= old)))
    if probes:
        # Retrospective interventions only. Keep the original acceptance masks available.
        uncovered = available & (before > -2.) & ((rc-ro >= .10) | (ro < .50) |
                                                  ((delta0 > .25) & (delta <= .15)))
        choices["swap"] = Choice(refined, accept)
        choices["no_cover"] = Choice(refined, strict & (uncovered | (second & neighbor)))
        choices["no_cover_gap"] = Choice(refined, strict & ((uncovered & (gap >= .08))
                                                           | (second & neighbor)))
    if evidence_at is not None:
        index = tuple(evidence_at)
        return choices, dict(peak=labels[best[index]], refined=dc[index], original=old[index],
                             gap=gap[index], corr=corr[index], old_corr=before[index],
                             reciprocal=close[index], owner=owner[index])
    return choices


def evidence(left, seed, d, texture):
    """Strongest reachable seed. Deterministic ties favor the earlier direction."""
    conf = (seed & texture).astype(float)
    depth = np.where(conf > 0, d, np.nan)
    for _ in range(6):
        c, z = conf.copy(), depth.copy()
        for dst, src in shifts(False):
            improve = (texture[dst] & (abs(left[src]-left[dst]) <= .15)
                       & (.85*conf[src] > c[dst]))
            c[dst][improve] = .85*conf[src][improve]
            z[dst][improve] = depth[src][improve]
        conf, depth = c, z
    return conf, depth


def refine(p, start, feet, fixed):
    """Batched alternating radiometry and damped plane steps. Never select using truth."""
    h, w = start.shape
    out = start.copy()
    corr = np.full_like(start, -2.)
    info = np.zeros_like(start)
    delta = np.ones_like(start)
    seen = np.zeros_like(start, dtype=bool)
    for slot, (rx, ry) in enumerate(FEET):
        y, x = np.nonzero(feet == slot)
        if not len(y):
            continue
        dy, dx = np.mgrid[-ry:ry+1, -rx:rx+1].reshape(2, -1)
        support = np.column_stack((np.ones_like(dx), dx, dy))
        if fixed:
            support = support[:, 1:]
        u, v = x[:, None]+dx, y[:, None]+dy
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rows = np.clip(v, 0, h-1)
        left = p.left[rows, np.clip(u, 0, w-1)]
        d0 = start[y, x]
        params = np.zeros((len(x), support.shape[1]))
        limits = np.array([.4, .15, .15])[-params.shape[1]:]
        bounds = np.array([.6, .55, .75])[-params.shape[1]:]
        alive = np.ones(len(x), dtype=bool)
        steps = 2 if fixed else 4
        for k in range(steps+1):
            col = u-d0[:, None]-params@support.T
            use = ok & (col >= 0.) & (col < w-1.)
            n = np.maximum(1, use.sum(axis=1))
            alive &= (n >= .75*len(dx))
            j = np.clip(np.floor(col).astype(int), 0, w-2)
            a = p.right[rows, j]
            g = p.right[rows, j+1]-a
            right = a+(col-j)*g
            ml, mr = (left*use).sum(axis=1)/n, (right*use).sum(axis=1)/n
            l = (left-ml[:, None])*use
            r = (right-mr[:, None])*use
            ll, lr = (l*l).sum(axis=1), (l*r).sum(axis=1)
            if k == steps:
                break
            # Hold fitted gain and bias fixed in this linearized step.
            gain = np.clip(lr/(ll+1.e-8), .7, 1.4)
            design = (g*use)[..., None]*support
            tr = design.swapaxes(1, 2)
            gram = tr@design+.001*np.eye(len(limits))
            rhs = tr@(r-gain[:, None]*l)[..., None]
            step = np.linalg.solve(gram, rhs)[..., 0]
            params = np.clip(params+np.clip(step, -limits, limits), -bounds, bounds)
            if not fixed:
                params[:, 0] = np.clip(d0+params[:, 0], 2., 18.)-d0
        gg = (g-((g*use).sum(axis=1)/n)[:, None])*use
        vl = ll/n
        value = lr/n/np.sqrt((vl+.0001)*((r*r).sum(axis=1)/n+.0001))
        ip = (gg*gg).sum(axis=1)/n-((gg*l).sum(axis=1)/n)**2/(vl+1.e-8)
        if not fixed:
            out[y, x] = np.clip(d0+params[:, 0], 2., 18.)
        corr[y, x] = np.where(alive, value, -2.)
        info[y, x] = np.where(alive, np.maximum(ip, 0.), 0.)
        delta[y, x] = abs(ml-mr)
        seen[y, x] = alive
    return out, corr, info, delta, seen
