"""R401 native multi-peak selection. This is not the frozen R398 solver."""
import numpy as np

if __package__:
    from .native82_field import need, gradient
else:
    from native82_field import need, gradient

GY, GX = (a.ravel() for a in np.mgrid[-4:5, -4:5].astype(np.int64))
MODES = ("photo", "open", "plane", "group", "no_anchor")
STEP = 512


def envelope(data, d, front, thick):
    """One nearest reliable layer per right bin. Signed 64-bit indices, no packed keys."""
    k = data.camera
    h, w = k.height, k.width
    shape = h*w
    yy, xx = np.nonzero(front & np.isfinite(d))
    xy = gradient(d)[yy, xx]
    mu, mv = xx+data.core[0]+k.offset-d[yy, xx], yy+data.core[1]
    z = d[yy, xx]
    dx, dy = xy.T
    # For Δv fixed, the right-line mean is shifted by -gy Δv, conditional variance below.
    var = (.68*(1.-dx))**2 + (.30**2 if thick else 0.)
    depth, opacity = np.zeros(shape), np.zeros(shape)
    count = 0
    for start in range(0, len(xx), 8192):
        sl = slice(start, start+8192)
        for dv in (-1, 0, 1):
            y = mv[sl]+dv
            mean = mu[sl]-dy[sl]*dv
            # Max conditional 3σ is below 3.5. Only opacity >= .08 is retained.
            for delta in range(-4, 5):
                x = np.rint(mean).astype(np.int64)+delta
                q = (x-mean)**2/var[sl]+(dv/.58)**2
                a = .96*np.exp(-.5*np.minimum(q, 100.))
                use = (q <= 9.) & (a >= .08) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
                count += int(use.sum())
                if not use.any():
                    continue
                p = y[use].astype(np.int64)*np.int64(w)+x[use]
                zz, aa = z[sl][use], a[use]
                index = np.lexsort((np.flatnonzero(use), -aa, -zz, p))
                select = index[np.r_[True, np.diff(p[index]) != 0]]
                p, zz, aa = p[select], zz[select], aa[select]
                better = (zz > depth[p]) | ((zz == depth[p]) & (aa > opacity[p]))
                depth[p[better]], opacity[p[better]] = zz[better], aa[better]
    return (depth.reshape(h, w), opacity.reshape(h, w)), dict(
        witnesses=len(xx), tested=len(xx)*27, deposits=count, cells=int((depth > 0).sum()))


def condition(obs, weights, center, fixed):
    """Two robust conditional plane fits. No untrusted old disparity counts as a vote."""
    fitted = center.copy()
    predicted = center[:, None]
    for tol in (2.5, 1.):
        w = weights / (1.+((obs-predicted)/tol)**2)**2
        mass = w.sum(1)
        prob = w/np.maximum(mass[:, None], 1.e-12)
        def avg(a):
            return (prob*a).sum(1)
        mx, my, md = avg(GX), avg(GY), avg(obs)
        x, y, t = GX-mx[:, None], GY-my[:, None], obs-md[:, None]
        xx, yy, xy = avg(x*x)+.12, avg(y*y)+.12, avg(x*y)
        xt, yt = avg(x*t), avg(y*t)
        det = xx*yy-xy*xy
        gx = np.where(mass > .35, ((yy*xt-xy*yt)/det).clip(-.65, .65), 0.)
        gy = np.where(mass > .35, ((xx*yt-xy*xt)/det).clip(-.65, .65), 0.)
        if not fixed:
            delta = (md-mx*gx-my*gy-center).clip(-2., 2.)
            fitted = center+np.where(mass > .35, delta, 0.)
        predicted = fitted[:, None]+gx[:, None]*GX+gy[:, None]*GY
    rmse = np.sqrt(avg((obs-predicted)**2))
    neff = mass*mass/np.maximum((w*w).sum(1), 1.e-12)
    return fitted, np.column_stack((gx, gy)), predicted, mass, neff, rmse


def evaluate(l, r, weights, visibility):
    w = weights*visibility
    wt = w.sum(1)
    norm = w/np.maximum(wt[:, None], 1.e-12)
    a = l-(l*norm).sum(1, keepdims=True)
    b = r-(r*norm).sum(1, keepdims=True)
    va, vb = (norm*a*a).sum(1), (norm*b*b).sum(1)
    ncc = (norm*a*b).sum(1)/np.maximum(np.sqrt(va*vb), 1.e-12)
    fraction = wt/weights.sum(1)
    eligible = ((va >= (2/255.)**2) & (vb >= (2/255.)**2) & (fraction >= .45) &
                (ncc >= .5) & (visibility[:, 40] > .2))
    cost = .15*(1.-ncc)+(norm*np.minimum(abs(l-r), .12)).sum(1)
    return eligible, cost, fraction


def transmit(env, q, y, k0, k1, f):
    z, a = env
    blocked0 = (z[y, k0] > q+1.5)*a[y, k0]
    blocked1 = (z[y, k1] > q+1.5)*a[y, k1]
    return 1.-((1-f)*blocked0+f*blocked1)


def select(data, bank, row):
    """Return dense or fallback estimates and common gate outcomes. Sees no reference."""
    y, x = np.nonzero(~np.isfinite(data.old))
    left, right = data.gray.astype(np.float64)/255.
    k = data.camera
    peak = bank["peaks"][:, :, 0]
    valid = np.isfinite(peak) & bank["front"]
    observed = np.where(valid, peak, bank["free"]).astype(float)
    weight = np.where(valid, bank["peak_quality"][:, :, 0], bank["quality"]).astype(float)
    need(np.isfinite(weight).all() and np.all((weight >= 0) & (weight <= 1)), "quality")
    weight[~np.isfinite(observed)] = 0.
    observed[~np.isfinite(observed)] = 0.
    thick, info = envelope(data, peak, valid, True)
    thin, info0 = envelope(data, peak, valid, False)
    out = {}
    for name in MODES:
        seed = bank["free" if name == "no_anchor" else "classic"].astype(float)
        out[name] = dict(values=seed, slope=gradient(seed), width=np.full_like(seed, .20),
                         source=np.full(seed.shape, 8, np.int64))
    origins = [bank["classic"], bank["classic"], bank["free"], row,
               *np.moveaxis(bank["peaks"], -1, 0), peak]
    budget = np.zeros(len(origins), dtype=np.int64)
    admissible = {name: budget.copy() for name in MODES}
    h, w = data.old.shape
    for j in range(0, len(x), STEP):
        xx, yy = x[j:j+STEP], y[j:j+STEP]
        px, py = xx[:, None]+GX, yy[:, None]+GY
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        u, v = px+data.core[0], py+data.core[1]
        need(np.all((v >= 0) & (v < k.height) & (u >= 0) & (u < k.width)), "left window")
        l = left[v, u]
        base = np.exp(-(GX*GX+GY*GY)/12. - np.abs(l-l[:, 40:41])/.16)
        ix, iy = px.clip(0, w-1), py.clip(0, h-1)
        obs = observed[iy, ix]
        vote = base*weight[iy, ix]*inside
        vote[:, 40] = 0.
        best = {name: np.full(len(xx), np.inf) for name in MODES}
        for number, origin in enumerate(origins):
            start = origin[yy, xx].astype(float)
            exists = np.isfinite(start)
            budget[number] += int(exists.sum())
            start = np.where(exists, start, data.lo+k.offset)
            d, slopes, q, mass, neff, sd = condition(obs, vote, start, number in (0, 7))
            admiss = exists & (d >= data.lo+k.offset-1e-4) & (d <= data.hi+k.offset+1e-4)
            xr = u+k.offset-q
            ok = ((xr >= 0.) & (xr <= k.width-1.) & (q > k.fx*k.base/120.)
                  & (q < k.fx*k.base/.21))
            safe = np.where(ok, xr, 0.)
            lo = np.floor(safe).astype(np.int64)
            hi = np.ceil(safe).astype(np.int64)
            frac = safe-lo
            r = (1.-frac)*right[v, lo]+frac*right[v, hi]
            witness = (neff >= 4.) & (mass > .7)
            penalty = .02*np.minimum(sd, .5)-.003*np.minimum(np.log1p(mass), 3.)
            for env, modes in ((None, ("photo", "open")), (thin, ("plane",)),
                               (thick, ("group", "no_anchor"))):
                trans = ok if env is None else ok*transmit(env, q, v, lo, hi, frac)
                geom, score, fraction = evaluate(l, r, base, trans)
                for tag in modes:
                    if tag == "no_anchor" and number in (0, 1, 3):
                        continue
                    accepted = admiss & geom
                    cost = score
                    if tag != "photo":
                        accepted &= witness
                        cost = score+penalty+.03*(1.-fraction)
                    admissible[tag][number] += int(accepted.sum())
                    better = accepted & (cost < best[tag]-1.e-9)
                    if not better.any():
                        continue
                    best[tag][better] = cost[better]
                    target = yy[better], xx[better]
                    rec = out[tag]
                    rec["values"][target] = d[better]
                    rec["source"][target] = number
                    rec["slope"][target] = slopes[better]
                    rec["width"][target] = np.clip(sd[better], .08, .42)
    log = dict(active_centers=len(x), nominees=budget.tolist(),
               # Missing nominees are masked, but incur arithmetic and right-array indexing.
               full_slots=int(len(x)*len(origins)), right_bilinear=int(len(x)*len(origins)*81),
               foreground=info, no_thickness=info0,
               gate={k: a.tolist() for k, a in admissible.items()})
    return out, log
