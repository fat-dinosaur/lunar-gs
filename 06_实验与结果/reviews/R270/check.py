"""R270. Coverage before conditional checks in T11 rectified image coordinates."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
E042 = HERE.parents[1]/'records'/'E042'
R267 = HERE.parent/'R267'
POSE = E042/'poses.json'


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        tab = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        tab.writeheader()
        tab.writerows(rows)


def median(a):
    a = a[np.isfinite(a)]
    return round(float(np.median(a)), 6) if len(a) else ''


def groups(seed):
    y, x = np.nonzero(np.isfinite(seed))
    d = seed[y, x].astype(float)
    box = (430 <= x) & (x <= 683) & (307 <= y) & (y <= 562)
    high = box & (d >= 256)
    need((high.sum(), x[high].min(), x[high].max(), y[high].min(), y[high].max(),
          d[high].min(), d[high].max()) == (1983, 430, 683, 307, 562, 275.25, 311.5625),
         'R267 spatial.csv')
    data = dict(high=high, local=box & ~high, other=~high)
    for name in ('high', 'local'):
        for suffix, cut in [('upper', y <= 375), ('lower', y > 375),
                            ('border', x-d < 368), ('inner', x-d >= 368)]:
            data[name+'_'+suffix] = data[name] & cut
    return x, y, d, data


def project(x, y, d, source, target, pose):
    k = source['K']
    pb = (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T
          * (k[0, 0]*source['baseline_m']/d)[:, None])
    r, t = pose[:3, :3], pose[:3, 3]
    need(np.max(abs(r.T @ r - np.eye(3))) < 1.e-12 and np.linalg.det(r) > 0, 'rotation')
    pa = (pb - t) @ r
    need(np.max(abs(pa @ r.T + t - pb)) < 1.e-10, 'round trip')
    k = target['K']
    z = pa[:, 2]
    inv = np.divide(1., z, out=np.full_like(z, np.nan), where=z > 0)
    u, v = (pa @ k.T)[:, :2].T * inv
    return u, v, k[0, 0]*target['baseline_m']*inv, z


def check_grid(x, y, valid):
    h, w = valid.shape
    inside = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    i = np.rint(np.where(inside, y, 0)).astype(int)
    j = np.rint(np.where(inside, x, 0)).astype(int)
    return inside, inside & valid[i, j], i, j


def coverage(title, x, y, d, z, target, masks):
    left, vl, i, j = check_grid(x, y, target['valid_left'])
    right, vr, _, _ = check_grid(x-d, y, target['valid_right'])
    both = vl & vr
    rows = []
    for name, m in masks.items():
        if not m.any():
            continue
        rows.append(dict(test=title, group=name, n=m.sum(), zmin_m=z[m].min(), zmax_m=z[m].max(),
                         front=(m & (z > 0)).sum(), left=(m & left).sum(),
                         stereo=(m & left & right).sum(), left_valid=(m & vl).sum(),
                         both_valid=(m & both).sum()))
    return rows, both, i, j


def windows(a, valid, x, y):
    # Evaluate at real-valued centres. Only nonzero interpolation weights require support.
    h, w = a.shape
    ok = (x >= 5) & (y >= 5) & (x <= w-6) & (y <= h-6)
    x, y = np.where(ok, x-5, 0), np.where(ok, y-5, 0)
    i, j = y.astype(int), x.astype(int)
    pixels = np.zeros((len(x), 11, 11))
    av = sliding_window_view(a, (11, 11))
    mv = sliding_window_view(valid, (11, 11))
    for u, wx in [(j, 1-(x-j)), (j+1, x-j)]:
        for v, wy in [(i, 1-(y-i)), (i+1, y-i)]:
            weight = wx*wy
            use = (weight > 0) & ok
            if use.any():
                loc = v[use], u[use]
                pixels[use] += av[loc] * weight[use, None, None]
                ok[use] &= mv[loc].all(axis=(1, 2))
    pixels = pixels.reshape(len(x), -1)
    pixels -= pixels.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(pixels, axis=1)
    ok &= norms > 1.e-7
    pixels[~ok] = np.nan
    return pixels/np.where(ok, norms, 1.)[:, None]


def correlate(target, use, x, y, choices):
    scores = {name: np.full(len(x), np.nan) for name in choices}
    src = np.flatnonzero(use)
    for batch in range(0, len(src), 2048):
        t = src[batch:batch+2048]
        left = windows(target['left'], target['valid_left'], x[t], y[t])
        for name, d in choices.items():
            right = windows(target['right'], target['valid_right'], x[t]-d[t], y[t])
            scores[name][t] = (left*right).sum(1)
    return scores


def compare(title, masks, target, x, y, d, both, i, j, base, seed):
    # Separate predictions at the rounded left address. No interpolation across gaps.
    s, a = base[i, j], seed[i, j]
    score = correlate(target, both, x, y, dict(fixed=d, minus=d+8, plus=d-8, s=s))
    fixed, minus, plus, fit = score.values()
    comp, photo = [], []
    for name, m in masks.items():
        if not m.any():
            continue
        for kind, pred in [('S', s), ('anchor', a)]:
            keep = m & both & np.isfinite(pred)
            diff = pred[keep]-d[keep]
            for eps in (1.5, 3.):
                comp.append(dict(test=title, group=name, kind=kind, eps_px=eps,
                                 n=m.sum(), valid=(m & both).sum(), measured=len(diff),
                                 farther=(diff < -eps).sum(), agree=(abs(diff) <= eps).sum(),
                                 nearer=(diff > eps).sum(), median_delta_px=median(diff),
                                 median_abs_px=median(abs(diff))))
        paired = m & both & np.isfinite(fixed+minus+plus)
        alt = m & both & np.isfinite(fixed+fit)
        u = alt & (s < d-32)
        v = alt & (s > d+32)
        photo.append(dict(test=title, group=name, n=m.sum(), valid=(m & both).sum(),
                          texture=(m & np.isfinite(fixed)).sum(), zncc=median(fixed[m]),
                          offset_n=paired.sum(), center=median(fixed[paired]),
                          minus=median(minus[paired]), plus=median(plus[paired]),
                          beats_both=(paired & (fixed > minus) & (fixed > plus)).sum(),
                          paired=alt.sum(), fixed=median(fixed[alt]), fit=median(fit[alt]),
                          fit_gain=median(fit[alt]-fixed[alt]),
                          far32=u.sum(), far_fixed=median(fixed[u]), far_fit=median(fit[u]),
                          far_gain=median(fit[u]-fixed[u]), far_better=(u & (fit > fixed)).sum(),
                          near32=v.sum(), near_fixed=median(fixed[v]), near_fit=median(fit[v]),
                          near_gain=median(fit[v]-fixed[v]), near_better=(v & (fit > fixed)).sum()))
    return comp, photo


def corner_bound(source, target, pose):
    from itertools import product
    x, y, d = np.array(list(product([430, 683], [307, 562], [275.25, 311.5625]))).T
    z = project(x, y, d, source, target, pose)[-1]
    return [float(z.min()), float(z.max())]


def inputs(src, pred, out, pair):
    # Reproduce R267/replay's image-only steps without loading any target or score tables.
    sys.path.insert(0, str(HERE.parents[2]/'05_算法代码'/'polar_init'))
    import predict as e
    name = pair+'.npz'
    info = e.SOURCE/'predictions.json'
    locked = load(R267/'freeze.json')
    need(digest(info) == locked['inputs'], 'R267 source manifest')
    row = load(info)['views'][pair]
    for p, key in [(src/'inputs'/name, 'input_sha256'), (src/'predictions'/name, 'sgbm_sha256'),
                   (pred/name, 'prediction_sha256')]:
        need(digest(p) == row[key], key)
    with np.load(src/'inputs'/name) as arc:
        cam = dict(arc)
    with np.load(src/'predictions'/name) as arc:
        d = arc['disparity_px']
    left, right = e.gray8(cam['left']), e.gray8(cam['right'])
    vl, vr = cam['valid_left'], cam['valid_right']
    fb = cam['K'][0, 0]*cam['baseline_m'].item()
    rev = e.sgbm(*map(np.fliplr, [right, left, vr, vl]), fb)[0]
    xr = e.right_col(d)
    lr = abs(np.fliplr(rev)[np.arange(len(d))[:, None], xr.clip(0, d.shape[1]-1)]-d) <= 1.5
    border = np.isfinite(d) & (d.shape[1]-1-xr < 368)
    seed = e.peaks(left, right, vl, vr, d, e.support(d) & (lr | border), border)
    with np.load(pred/name) as p:
        need(np.array_equal(p['anchor'], np.isfinite(seed)), pair+' anchor')
        need(np.array_equal(p['reverse_border'], border), pair+' border')
        need(np.array_equal(np.isfinite(p['disparity_px']), np.isfinite(d)), pair+' support')
    target = out/(pair+'_seed.npz')
    np.savez(target, seed=seed)
    if pair != 'B_30':
        need(digest(target) == locked['files'][target.name], target.name)
    print(pair, int(np.isfinite(seed).sum()), digest(target), flush=True)
    return cam, d, seed


def run(src, pred, out):
    out.mkdir(parents=True, exist_ok=False)
    source, original, seed = inputs(src, pred, out, 'B_270')
    x, y, d, masks = groups(seed)
    target, s, a = inputs(src, pred, out, 'A_270')
    pose = np.array(load(POSE)['B']['30']['transform'])
    bound = corner_bound(source, target, pose)
    u, v, da, z = project(x, y, d, source, target, pose)
    cov, both, i, j = coverage('A_270', u, v, da, z, target, masks)
    write(out/'coverage.csv', cov)
    print(bound, cov[:3], flush=True)
    comp, photo = compare('A_270', masks, target, u, v, da, both, i, j, s, a)
    if (both & masks['high']).sum()*2 < masks['high'].sum():
        target, s, a = inputs(src, pred, out, 'B_30')
        for item in ('K', 'baseline_m'):
            need(np.array_equal(source[item], target[item]), item)
        z = source['K'][0, 0]*source['baseline_m']/d
        for key, dest, sd, sa in [('B_30', target, s, a), ('B_270', source, original, seed)]:
            extra, both, i, j = coverage(key, x, y, d, z, dest, masks)
            cov += extra
            c, p = compare(key, masks, dest, x, y, d, both, i, j, sd, sa)
            comp += c
            photo += p
    write(out/'coverage.csv', cov)
    write(out/'matches.csv', comp)
    write(out/'photo.csv', photo)
    return bound


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
