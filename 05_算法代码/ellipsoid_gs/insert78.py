"""R386. Calibrated stereo birth, single step. No I/O or evaluation labels.

camera: field.Rig in metres, disparity uL-uR in px. Pass field.read(...) and
images[eye,v,u] in [0,1]. The returned field is complete, including old rows.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

if __package__:
    from . import field, propose78 as one, insert78_cache as cache
else:
    import field
    import propose78 as one
    import insert78_cache as cache


ARMS = ('guard', 'disjoint', 'joint', 'fixed', 'color', 'flat', 'ncc')
SIZES = (1.25, 2., 3.)


@dataclass
class Scene:
    index: cache.Index
    photos: np.ndarray
    residual: np.ndarray
    valid: np.ndarray
    sigma: np.ndarray
    anchors: list
    grid: np.ndarray


@dataclass
class Atom:
    row: dict
    pixel: np.ndarray
    delta: np.ndarray
    opacity: np.ndarray
    info: dict

    @property
    def z(self):
        return float(self.row['xyz'][2])


def _mad(x):
    return max(1./255, 1.4826*np.median(abs(x-np.median(x)))) if x.size else 1.


def prepare(camera, images, state, bounds, budget, bg, valid, max_events):
    lo, hi = bounds
    c = camera
    if not (0 < lo <= hi < c.width and isinstance(budget, int) and budget > 0):
        raise ValueError("disparity bounds or anchor budget")
    if any(state[k].dtype not in (np.float32, np.float64) for k in field.KEYS[:5]):
        raise ValueError("float32 or float64 field required")
    grid = np.arange(np.ceil(2*lo), np.floor(2*hi)+1)*.5
    if not len(grid):
        raise ValueError("empty absolute grid")
    x = np.asarray(images, float)
    ok = np.ones_like(x, bool) if valid is None else np.asarray(valid, bool)
    if (x.shape != (2, c.height, c.width) or ok.shape != x.shape or
            not np.all((x[ok] >= 0) & (x[ok] <= 1))):
        raise ValueError("normalized stereo and camera validity required")
    x = np.where(ok, x, 0.)
    idx = cache.build(c, state, bg, max_events)
    r = np.where(ok, x-idx.image, 0.)
    sigma = np.array([_mad(t[::2][m[::2]]) for t, m in zip(r, ok)])
    mask = ok[0].copy()
    mask[1::2] = False
    w = gaussian_filter(mask.astype(float), 1.3, mode='constant')
    smoothed = gaussian_filter(r[0]*mask, 1.3, mode='constant')
    power = abs(smoothed)/np.maximum(w, 1.e-16)
    v, u = np.ogrid[:c.height, :c.width]
    legal = ((u >= grid[0]+4) & (u < c.width-4) & (v >= 4) &
             (v < c.height-4) & ok[0, 2*(v//2), u])
    power[~legal] = 0
    vi, ui = np.where((power > 1.e-12) & (power == maximum_filter(power, size=9)))
    points = []
    for j in np.argsort(-power[vi, ui], kind='stable'):
        x0, y0 = int(ui[j]), int(vi[j])
        if all(max(abs(x0-a), abs(y0-b)) > 4 for a, b in points):
            points.append((x0, y0))
            if len(points) == budget:
                break
    return Scene(idx, x, r, ok, sigma, points, grid)


def _correlations(s, u, v, ds):
    v -= v % 2
    ncc = one._ncc(s.photos, u, v, ds)
    if not s.valid.all():
        y = v+np.arange(-4, 5, 2)[:, None]
        x = u+np.arange(-4, 5)
        xr = x[None, None, :]-ds[:, None, None]
        ok = (s.valid[1, y, np.floor(xr).astype(int)] &
              s.valid[1, y, np.ceil(xr).astype(int)]).all((1, 2))
        ncc[~(ok & s.valid[0, y, x].all())] = -np.inf
    return ncc


def _fit(res, x, b, how, left):
    if how in ('joint', 'flat'):
        if how == 'flat':
            b = np.full_like(x, .2)
        f = one.triangle(res, x, b)
        a = f.a
        color = np.divide(f.b, a, where=a > 0, out=np.zeros_like(a))
    else:
        a = np.full(len(x), .65)
        color = np.full(len(x), left)
        if how == 'color':
            num = (x*(res/.65+x*b)).sum(1)
            color = np.clip(num/np.maximum((x*x).sum(1), 1.e-300), 0., 1.)
    a = a.astype('f4').astype(float)
    # Interior colour avoids an immediate change when imported as optimizer logits.
    color = color.clip(.0002, .9998).astype('f4').astype(float)
    delta = x*a[:, None]*(color[:, None]-b)
    return np.column_stack((((2*res-delta)*delta).sum(1), a, color))


def _proposal(s, u, v, families):
    ds = s.grid[s.grid <= u-4]
    ds = np.repeat(ds, len(SIZES))
    size = np.resize(SIZES, len(ds))
    geom = one._geometry(s.index.cam, u, v, ds, size)
    left = s.photos[0, v-v%2, u]
    stats = {mode: [] for mode in families}
    cam = s.index.cam
    for start in range(0, len(ds), 48):
        local = {k: a[start:start+48] for k, a in geom.items()}
        p, g, x, b = cache.windows(s.index, local)
        mask = s.valid.ravel()[p] & ((p//cam.width % cam.height) % 2 == 0)
        shape = (len(p), -1)
        y = np.where(mask & (g > 0), s.residual.ravel()[p], 0.).reshape(shape)
        for how in families:
            w = (g if how == 'flat' else x)*mask
            stats[how].append(_fit(y, w.reshape(shape), b.reshape(shape), how, left))
    return geom, ds, size, {k: np.concatenate(t) for k, t in stats.items()}


def _winner(s, anchor, proposed, mode):
    geom, ds, size, tables = proposed
    u, v = s.anchors[anchor]
    t = tables[mode if mode in tables else 'joint']
    allowed = np.ones(len(ds), bool)
    if mode == 'ncc':
        grid = ds[::len(SIZES)]
        corr = _correlations(s, u, v, grid)
        if not np.isfinite(corr).any():
            return None
        allowed = ds == grid[np.argmax(corr)]
    best = int(np.argmax(np.where(allowed, t[:, 0], -np.inf)))
    gain, a, color = t[best]
    alt = t[abs(ds-ds[best]) > 1, 0].max(initial=0.)
    row = {k: q[best].copy() for k, q in geom.items()}
    p, g, x, b = cache.windows(s.index, {k: val[None] for k, val in row.items()})
    hit = g > 0
    delta = x[hit]*a*(color-b[hit])
    row.update(alpha=float(a), gray=float(color))
    info = dict(anchor=anchor, u=u, v=v, d=float(ds[best]), size=float(size[best]),
                slot=best, gain=float(gain), far=float(alt), alpha=float(a),
                gray=float(color), support=hit.sum(2)[0].tolist())
    return Atom(row, p[hit], delta, g[hit]*a, info)


def changes(atoms):
    """Union-pixel deltas with each individual removal, without recomputing the scene.

    For disjoint rays the other atoms are identity maps. At equal z the earlier
    committed proposal has a smaller id, so it is applied last in the reverse fold.
    """
    pixels = np.unique(np.concatenate([a.pixel for a in atoms]))
    steps = sorted(range(len(atoms)), key=lambda i: (atoms[i].z, i), reverse=True)
    idx = [np.searchsorted(pixels, a.pixel) for a in atoms]
    joint = np.zeros(len(pixels))
    effect = [None]*len(atoms)
    for i in steps:
        q = idx[i]
        a = atoms[i]
        effect[i] = a.delta-a.opacity*joint[q]
        joint[q] += effect[i]
    front = np.ones(len(pixels))
    for i in reversed(steps):
        q = idx[i]
        effect[i] *= front[q]
        front[q] *= 1.-atoms[i].opacity
    return pixels, joint, idx, effect


def _gate(scene, p, r, delta):
    c = scene.index.cam
    y = p//c.width
    group = 2*(y//c.height)+(y % c.height) % 2
    d = delta*scene.valid.ravel()[p]
    count = lambda v: np.bincount(group, weights=v, minlength=4)
    energy = count(d*d)
    gain = count((2*r-d)*d)
    neff = energy**2/np.maximum(count(d**4), 1.e-300)
    floor = np.maximum(.25*energy, 3.5*np.repeat(scene.sigma, 2)*np.sqrt(energy))
    status = 'sparse' if (neff < 3).any() else ('weak' if (gain <= floor).any() else 'pass')
    return status, dict(gain=gain.tolist(), effective=neff.tolist(), floor=floor.tolist())


def _check(scene, atoms):
    p, joint, idx, marginal = changes(atoms)
    residual = scene.residual.ravel()[p]-joint
    results = []
    for q, extra in zip(idx, marginal):
        # Against the field *without* this one, all other selected colours fixed.
        results.append(_gate(scene, p[q], residual[q]+extra, extra))
    return results


def _select(s, candidates, mode):
    accepted = []
    guarded = mode in ('guard', 'disjoint')
    trail = []
    for j, a in enumerate(candidates):
        if a is None:
            trail.append(dict(anchor=j, reason='no_correlation'))
    for a in sorted((x for x in candidates if x is not None), key=lambda t: -t.info['gain']):
        row = dict(a.info)
        trail.append(row)
        if row['gain'] <= 0:
            row['reason'] = 'null'
            continue
        if guarded:
            if row['alpha'] < .1 or row['far'] >= .95*row['gain']:
                row['reason'] = 'thin' if row['alpha'] < .1 else 'rival'
                continue
            status, row['alone'] = _gate(s, a.pixel, s.residual.ravel()[a.pixel], a.delta)
            if status != 'pass':
                row['reason'] = status
                continue
        overlap = [i for i, prev in enumerate(accepted)
                   if np.intersect1d(prev.pixel, a.pixel, assume_unique=True).size]
        row['overlap'] = overlap
        if guarded and overlap:
            if mode == 'disjoint':
                row['reason'] = 'overlap'
                continue
            fails = [i for i, (status, _) in enumerate(_check(s, accepted+[a]))
                     if status != 'pass']
            if fails:
                row.update(reason='conflict', failed=fails)
                continue
        row.update(reason='birth', order=len(accepted))
        accepted.append(a)
    if accepted:
        post = _check(s, accepted)
        for row in trail:
            if row['reason'] == 'birth':
                status, row['final'] = post[row['order']]
                if guarded and status != 'pass':
                    raise ArithmeticError("final veto")
    return accepted, trail


def append(state, atoms, step=None, first_id=None):
    """Preserve input rows exactly. Optional external counters survive pruning."""
    start = int(state['id'].max())+1
    born = int(state['born'].max())+1
    if first_id is not None:
        if not isinstance(first_id, int) or first_id < start:
            raise ValueError('history counter')
        start = first_id
    if step is not None:
        if not isinstance(step, int) or step < born:
            raise ValueError('birth step')
        born = step
    n = len(atoms)
    if not n:
        return {k: state[k].copy() for k in field.KEYS}
    if (start+n-1 > np.iinfo(state['id'].dtype).max or
            born > np.iinfo(state['born'].dtype).max):
        raise OverflowError("lineage")
    ext = {k: [a.row[k] for a in atoms] for k in field.KEYS[:5]}
    ext.update(id=range(start, start+n), parent=[-1]*n, born=[born]*n)
    out = {k: np.concatenate((state[k], np.asarray(v, dtype=state[k].dtype)))
           for k, v in ext.items()}
    field.validate(out)
    return out


def compare(camera, images, state, *, bounds, methods=ARMS, budget=12, bg=.2, valid=None,
            max_events=cache.MAX_EVENTS, step=None, first_id=None):
    """Compute any subset once. Returns {method: (full_state, audit)}, common_audit."""
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(ARMS):
        raise ValueError('methods')
    start = perf_counter()
    s = prepare(camera, images, state, bounds, budget, bg, valid, max_events)
    prepared = perf_counter()
    candidates = {mode: [] for mode in methods}
    families = [m for m in ('joint', 'fixed', 'color', 'flat')
                if m in methods or (m == 'joint' and set(methods) & {'ncc', 'guard', 'disjoint'})]
    grids = []
    for j, (u, v) in enumerate(s.anchors):
        bank = _proposal(s, u, v, families)
        ds = bank[1]
        grids.append([u, v, float(ds[0]), float(ds[-1]), len(ds)])
        for mode in methods:
            candidates[mode].append(_winner(s, j, bank, mode))
    tried = perf_counter()
    out = {}
    for mode in methods:
        accepted, trail = _select(s, candidates[mode], mode)
        out[mode] = append(state, accepted, step, first_id), trail
    info = dict(grids=grids, noise=s.sigma.tolist(), events=len(s.index.key)-1,
                index_bytes=s.index.nbytes, proposed=sum(t[4] for t in grids),
                seconds=[prepared-start, tried-prepared, perf_counter()-tried])
    return out, info


def insert(camera, images, state, *, bounds, method='guard', **kwargs):
    """Single arm entry. Returns complete field and a serializable trace."""
    outputs, common = compare(camera, images, state, bounds=bounds, methods=(method,), **kwargs)
    full, log = outputs[method]
    return full, dict(common, method=method, decisions=log)
