"""R251. Signed inputs only. No fitting or pixel exports."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
import numpy as np

REC = Path(__file__).resolve().parents[2] / 'records'
PAIRS = [f'{s}_{a}' for s in 'ABC' for a in (30, 270)]
RADII = [0, 4, 12, 36, 108, 324, 972]
HULL = ['none', 'single_side', 'boundary', 'around']
LAYERS = ['all', 'fine', 'mid', 'gross']


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def signed(path, expected):
    need(digest(path) == expected, f'input digest {path.name}')
    return np.load(path, allow_pickle=False)


def read(path):
    return json.loads((REC / path).read_text('utf-8'))


def records(path):
    with (REC / path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def rect_count(mask, y, x, radius):
    h, w = mask.shape
    dtype = np.int32 if mask.dtype == bool else np.float64
    ii = np.zeros((h+1, w+1), dtype)
    ii[1:, 1:] = mask.cumsum(0, dtype=dtype).cumsum(1, dtype=dtype)
    low, high = np.maximum(y-radius, 0), np.minimum(y+radius+1, h)
    left, right = np.maximum(x-radius, 0), np.minimum(x+radius+1, w)
    return ii[high, right] - ii[high, left] - ii[low, right] + ii[low, left]


def classify(mask, y, x, radius):
    """Row endpoints preserve the convex hull, with the center itself excluded."""
    h, w = mask.shape
    cols = np.arange(w, dtype=np.int32)
    prev = np.maximum.accumulate(np.where(mask, cols, -1), axis=1)
    following = np.minimum.accumulate(np.where(mask, cols, w)[:, ::-1], axis=1)[:, ::-1]
    out = np.zeros(len(y), np.int8)
    for r in np.unique(radius):
        if not r:
            continue
        ids = np.flatnonzero(radius == r)
        dy = np.arange(-r, r+1)
        batch = max(1, 300000 // len(dy))
        for i in range(0, len(ids), batch):
            take = ids[i:i+batch]
            cx = x[take, None]
            v = y[take, None]+dy
            row = np.clip(v, 0, h-1)
            # On the central row the extreme nonzero offsets still represent
            # every nonempty side, even when one endpoint is the center.
            lo = following[row, np.maximum(cx-r, 0)]-cx
            hi = prev[row, np.minimum(cx+r, w-1)]-cx
            angles = []
            for offset in (lo, hi):
                good = (v == row) & (lo <= hi) & ((offset != 0) | (dy != 0))
                angles.append(np.where(good, np.arctan2(dy, offset), np.inf))
            theta = np.sort(np.hstack(angles), axis=1)
            n = np.isfinite(theta).sum(1)
            need((n > 0).all(), 'no other anchors')
            first = theta[:, 0]
            last = theta[np.arange(len(take)), n-1]
            # Fill trailing infinities with the last angle, then close the cycle.
            gap = np.maximum(2*np.pi + first-last,
                             np.diff(np.minimum(theta, last[:, None]), axis=1).max(1))
            out[take] = np.where(abs(gap-np.pi) < 1e-10, 2, np.where(gap > np.pi, 1, 3))
    return out


def exhaustive():
    """All nonempty subsets of eight neighbors, via integer half-plane signs."""
    m = np.zeros((5, 5*255), bool)
    offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    expected = []
    y, x = np.full(255, 2), np.arange(255)*5+2
    for k in range(255):
        dirs = [p for b, p in enumerate(offsets) if (k+1) & (1 << b)]
        for i, j in dirs:
            m[y[k]+i, x[k]+j] = True
        # A supporting line through the origin touches a nonzero vector.
        # If the hull touches the origin on its boundary, an opposite pair exists.
        half = any(all(i*b-j*a >= 0 for a, b in dirs) for i, j in dirs)
        opposite = any((-i, -j) in dirs for i, j in dirs)
        expected.append(3 if not half else (2 if opposite else 1))
    for center in (False, True):
        m[y, x] = center
        need(np.array_equal(classify(m, y, x, np.ones(255, int)), expected), 'toy hull')
    # Cropped window and a slanting supporting line through neither axis.
    m = np.zeros((9, 9), bool)
    m[0, 4] = m[1, 2] = m[2, 0] = m[0, 7] = True
    need(classify(m, np.array([1]), np.array([2]), np.array([8]))[0] == 2, 'slant')
    m[2, 0] = False
    need(classify(m, np.array([1]), np.array([2]), np.array([8]))[0] == 1, 'corner')


def pair(key, base, corrected, init):
    source = read('E042/predictions.json')['views'][key]
    photo = read('E044/predictions.json')['views'][key]
    blocks = read('E049/predictions.json')['blocks']
    refhash = read('E042/scores.json')[key[0]]['reference_sha256']
    need(source['input_sha256'] == photo['input_sha256'] and
         source['prediction_sha256'] == photo['sgbm_sha256'], 'cross-lock')
    filename = key+'.npz'
    with signed(base/'eval'/(key[0]+'.npz'), refhash) as f:
        q = f['q'].astype(bool)
        z, d = f['depth_m'].astype(float), f['disparity_px'].astype(float)
    with signed(base/'run/inputs'/filename, source['input_sha256']) as f:
        valid = f['valid_left'].astype(bool)
        fb = float(f['K'][0, 0])*float(f['baseline_m'])
    with signed(base/'run/predictions'/filename, source['prediction_sha256']) as f:
        zs, ds = f['depth_m'].astype(float), f['disparity_px'].astype(float)
    with signed(corrected/filename, photo['prediction_sha256']) as f:
        zp, dp = f['depth_m'].astype(float), f['disparity_px'].astype(float)
        anchor, border = f['anchor'], f['reverse_border']
        radius = f['radius_px'].astype(int)
        protect, fallback = f['protected'], f['fallback']
    live = np.isfinite(ds)
    need(all(np.array_equal(live, np.isfinite(arr)) for arr in (zs, dp, zp)), 'finite')
    need((~live | valid).all() and (z[q] > 0).all() and (d[q] > 0).all(), 'domain')
    common = live & q
    es, ep = abs(zs[common]-z[common]), abs(zp[common]-z[common])
    full = next(row for row in records('E044/trials.csv') if row['id'] == key)
    need(common.sum() == int(full['predicted']) and
         ((es <= 1) & (ep > 1)).sum() == int(full['photo_new_gross']), 'E044 full')
    pick = np.zeros_like(q)
    raw = {'sgbm': [], 'photo': []}
    for top in range(80, 1100, 192):
        pick[top+16:top+80] = True
        sl = slice(top, top+96)
        for method, disp in [('sgbm', ds), ('photo', dp)]:
            tag = f'{key}_{method}_{top}'
            with signed(init/tag/'init.npz', blocks[tag]['files']['init.npz']) as f:
                mask = f['mask'].astype(bool)
                need(np.array_equal(mask, live[sl] & valid[sl]), 'init support')
                need(mask.sum() == blocks[tag]['kernels'], 'kernels')
                start = f['start'].astype(float)
                center = f['raw'].astype(float)
                need(np.array_equal(start, disp[sl][mask]), 'disparity mismatch')
                need(np.array_equal(center, (fb/start).astype('float32')), 'init z')
                raw[method].append(center[(pick[sl] & q[sl])[mask]])
    y, x = np.nonzero(common & pick)
    for row in records('E049/coverage.csv'):
        if row['pair'] == key:
            need(int(row['q']) == (pick & q).sum() and int(row['fixed']) == len(x)
                 and int(row['intersect']) == len(x) and float(row['fb']) == fb, 'coverage')
    truth = z[y, x]
    s = np.concatenate(raw['sgbm'])-truth
    p = np.concatenate(raw['photo'])-truth
    saved_s, saved_p = abs(zs[y, x]-truth), abs(zp[y, x]-truth)
    fine = (saved_s <= 1) & (abs(ds[y, x]-d[y, x]) <= 1)
    layer = np.where(fine, 1, np.where(saved_s <= 1, 2, 3))
    err = [abs(s), abs(p)]
    r = radius[y, x]
    b = border[y, x]
    xr = np.floor(x-ds[y, x]+.5).astype(int)
    need(np.array_equal(b, q.shape[1]-1-xr < 368), 'reverse_border')
    need(np.isin(r, RADII).all() and np.array_equal(r == 0, fallback[y, x]), 'radius')
    count = rect_count(anchor, y, x, r)
    need(((r == 0) | ((count >= 8) & ((r == 972) | (count >= .03*(2*r+1)**2)))).all(),
         'window support')
    hull = classify(anchor, y, x, r)
    # Independent direct angle check on a systematic subset of every radius.
    for size in np.unique(r[r > 0]):
        ids = np.flatnonzero(r == size)
        for i in ids[::max(1, len(ids)//20)]:
            row, col = max(0, y[i]-size), max(0, x[i]-size)
            v, u = np.nonzero(anchor[row:y[i]+size+1, col:x[i]+size+1])
            need(len(v) == count[i], 'count mismatch')
            v, u = v+row-y[i], u+col-x[i]
            t = np.sort(np.arctan2(u, v)[(v != 0) | (u != 0)])
            excess = np.diff(np.r_[t, t[0]+2*np.pi]).max()-np.pi
            need(hull[i] == (2 if abs(excess) < 1e-10 else (1 if excess > 0 else 3)),
                 'full angle check')
    for row in records('E049/trials.csv'):
        if row['pair'] != key or row['mode'] != 'raw' or row['view'] != 'center':
            continue
        if row['layer'] not in LAYERS:
            continue
        j = LAYERS.index(row['layer'])
        a = err[int(row['init'] == 'photo')]
        e = a if not j else a[layer == j]
        need(int(row['n']) == len(e) and int(row['gross']) == (e > 1).sum()
             and int(row['lt20']) == (e <= .02).sum()
             and abs(e.mean()-float(row['mae'])) < 1e-11, 'E049 table')
    check = dict(pair=key, full_n=len(es), full_new=int(full['photo_new_gross']),
                 q=int((pick & q).sum()), n=len(x))
    for name, old, now in [('s', saved_s, abs(s)), ('p', saved_p, abs(p))]:
        check[name+'_flip1m'] = int(((old > 1) != (now > 1)).sum())
        check[name+'_flip20mm'] = int(((old <= .02) != (now <= .02)).sum())
        check[name+'_saved20mm'] = int((old <= .02).sum())
    # R251 addendum. Raw anchor disparities are multiples of 1/16 pixel,
    # so the integral image sums are exact in float64 at this image size.
    vals = ds[anchor]
    need(((vals >= 65) & (vals < 367) & (16*vals == np.rint(16*vals))).all(), 'anchor')
    total = rect_count(np.where(anchor, ds, 0.), y, x, r)
    mu = total / np.maximum(1, count)
    fit = ~protect[y, x] & ~fallback[y, x]
    limit = .75 + .35*r + .001
    lo = np.maximum(64., mu-limit)
    hi = np.minimum(367., mu+limit)
    need(((lo[fit] <= dp[y, x][fit]) & (dp[y, x][fit] <= hi[fit])).all(), 'step bound')
    lower = np.maximum(0., np.maximum(fb/hi-truth, truth-fb/lo)-.00001)
    need((lower[fit] <= abs(p[fit])).all(), 'depth lower bound')
    return check, dict(s=abs(s), p=abs(p), near=p < 0, layer=layer, r=r, hull=hull,
                       fit=fit, lower=lower, mean_step=mu-ds[y, x], residual=dp[y, x]-mu,
                       shift=dp[y, x]-ds[y, x], anchor=anchor[y, x], border=b,
                       protect=protect[y, x], fallback=fallback[y, x],
                       edge=(ds[y, x] < 65) | (ds[y, x] >= 367))


def groups(data):
    s, p = data['s'], data['p']
    a, b = s > 1, p > 1
    fine = data['layer'] == 1
    return dict(all=np.ones(len(s), bool), rescued=a & ~b, new=~a & b,
                both=a & b, neither=~a & ~b, fine=fine, mid=data['layer'] == 2,
                fine_new=fine & b, fine_worse=fine & (p > s), fine_better=fine & (p < s),
                fine_worse_non_gross=fine & (p > s) & ~b, loss20=(s <= .02) & (p > .02))


def counts(mask):
    return int(np.count_nonzero(mask))


def rounded(v):
    return round(float(v), 9)


def effects(s, p):
    best = np.minimum(s, p)
    delta = (p-s)*1000
    a, b = s > 1, p > 1
    good, ok = s <= .02, p <= .02
    rescued, new, both = counts(a & ~b), counts(~a & b), counts(a & b)
    keep, gain = counts(good & ok), counts(~good & ok)
    need(rescued+both == counts(a) and new+both == counts(b)
         and both == counts(best > 1) and counts(best <= .02) == counts(good)+gain
         and keep+gain == counts(ok), 'transition')
    return dict(n=len(s), s_mm=rounded(1000*s.mean()), p_mm=rounded(1000*p.mean()),
                best_mm=rounded(1000*best.mean()), s_gross=counts(a), p_gross=counts(b),
                rescued=rescued, new=new, both=both, neither=counts(~a & ~b),
                s20=counts(good), p20=counts(ok), keep20=keep, gain20=gain,
                loss20=counts(good & ~ok), best20=counts(best <= .02),
                better=counts(delta < 0), worse=counts(delta > 0),
                gain_mm=rounded(-delta[delta < 0].sum()/len(s)),
                damage_mm=rounded(delta[delta > 0].sum()/len(s)),
                new_delta_mm=rounded(delta[~a & b].sum()/len(s)))


def profile(data, mask):
    a = {k: v[mask] for k, v in data.items()}
    abs_step = abs(a['shift'])
    q50, q95 = np.quantile(abs_step, [.5, .95])
    out = dict(n=len(abs_step), q50_px=rounded(q50), q95_px=rounded(q95),
               gt08=counts(abs_step > .8), positive_step=counts(a['shift'] > 0),
               photo_nearer_than_scan=counts(a['near']), photo20=counts(a['p'] <= .02),
               photo100=counts(a['p'] <= .1))
    for name in ('anchor', 'protect', 'fallback', 'border', 'edge'):
        out[name] = counts(a[name])
    for r in RADII:
        out[f'r{r}'] = counts(a['r'] == r)
    for i, name in enumerate(HULL):
        out[name] = counts(a['hull'] == i)
    need(sum(out[h] for h in HULL) == out['n'], 'hull totals')
    return out


def support(data):
    # Same denominator for all partitions. Group by the actual radius and
    # off-center anchor hull. Use an extra row axis for partition sums.
    masks = groups(data)
    s, p = data['s'], data['p']
    delta = (p-s)*1000
    fine = masks['fine']
    step = abs(data['shift']) > .8
    by = dict(n=masks['all'], rescued=masks['rescued'], new=masks['new'], both=masks['both'],
              fine=fine, fine_new=masks['fine_new'], fine_worse=masks['fine_worse'],
              fine_better=masks['fine_better'], fine_loss20=fine & masks['loss20'])
    for name in ('border', 'anchor', 'protect', 'gt08'):
        a = step if name == 'gt08' else data[name]
        for key in ('fine', 'fine_new', 'rescued', 'new', 'both'):
            by[key+'_'+name] = a & masks[key]
    sums = dict(fine_gain_mm=np.where(fine, np.maximum(-delta, 0), 0),
                fine_damage_mm=np.where(fine, np.maximum(delta, 0), 0),
                fine_new_delta_mm=np.where(masks['fine_new'], delta, 0),
                fine_net_gt08_mm=np.where(fine & step, delta, 0),
                fine_net_border_mm=np.where(fine & data['border'], delta, 0),
                fine_net_anchor_mm=np.where(fine & data['anchor'], delta, 0))
    idx = 4*np.searchsorted(RADII, data['r'])+data['hull']
    hist = {k: np.bincount(idx, weights=v) for k, v in (by | sums).items()}
    need(abs((hist['fine_damage_mm']-hist['fine_gain_mm']).sum()-delta[fine].sum()) < 1e-5,
         'damage ledger')
    for i in np.flatnonzero(hist['n']):
        yield dict(r_px=RADII[i//4], hull=HULL[i % 4],
                   **{k: int(hist[k][i]) for k in by},
                   **{k: rounded(hist[k][i]) for k in sums})


def addendum(key, data):
    masks = groups(data)
    targets = {k: masks[k] for k in ('all', 'fine', 'fine_worse', 'fine_new',
                                      'rescued', 'new', 'both')}
    if key in ('B_30', 'B_270'):
        r = 4 if key == 'B_30' else 108
        around = (data['hull'] == 3) & (data['r'] == r)
        targets[f'fine_around_{r}'] = masks['fine'] & around
        targets[f'fine_new_around_{r}'] = masks['fine_new'] & around
    for name, mask in targets.items():
        if not mask.any():
            continue
        fit = mask & data['fit']
        row = dict(pair=key, group=name, n=counts(mask), fit=counts(fit))
        for col in ('shift', 'mean_step', 'residual'):
            a = data[col][fit]
            row[col+'_positive'] = counts(a > 0)
            row[col+'_negative'] = counts(a < 0)
            row[col+'_q50_abs_px'] = rounded(np.median(abs(a))) if len(a) else ''
            row[col+'_q95_abs_px'] = rounded(np.quantile(abs(a), .95)) if len(a) else ''
        offset_lb = np.maximum(abs(data['residual'][fit])-.751, 0.)
        lb, s, p = (data[k][fit] for k in ('lower', 's', 'p'))
        yield dict(**row, mean_gt08=counts(abs(data['mean_step'][fit]) > .8),
                   offset_lb_gt08=counts(offset_lb > .8),
                   offset_lb_q50_px=rounded(np.median(offset_lb)) if len(lb) else '',
                   forced_worse=counts(lb > s), forced_gross=counts(lb > 1),
                   forced_damage_mm=rounded(1000*np.maximum(lb-s, 0.).sum()),
                   actual_damage_mm=rounded(1000*np.maximum(p-s, 0.).sum()))


def main(base, corrected, init, out):
    need(not out.exists(), 'fresh output required')
    exhaustive()
    checks, samples = [], {}
    for key in PAIRS:
        check, samples[key] = pair(key, base, corrected, init)
        print('verified', key, flush=True)
        checks.append(check)
    pooled = {k: np.concatenate([samples[key][k] for key in PAIRS]) for k in samples[PAIRS[0]]}
    need(sum(row['q'] for row in checks) == 1768892 and len(pooled['s']) == 1420202,
         'pooled counts')
    metrics, profiles, detail, bounds = [], [], [], []
    for key, data in (samples | {'pooled': pooled}).items():
        for j, layer in enumerate(LAYERS):
            mask = data['layer'] == j if j else np.ones(len(data['s']), bool)
            metrics.append(dict(pair=key, layer=layer, **effects(data['s'][mask], data['p'][mask])))
        for name, mask in groups(data).items():
            if mask.any():
                profiles.append(dict(pair=key, group=name, **profile(data, mask)))
        detail.extend(dict(pair=key, **row) for row in support(data))
        bounds.extend(addendum(key, data))
    out.mkdir(parents=True)
    save(out/'coverage.csv', checks)
    save(out/'metrics.csv', metrics)
    save(out/'groups.csv', profiles)
    save(out/'support.csv', detail)
    save(out/'bounds.csv', bounds)
    files = ['E042/predictions.json', 'E042/scores.json', 'E044/predictions.json',
             'E044/trials.csv', 'E049/predictions.json', 'E049/trials.csv', 'E049/coverage.csv']
    hashes = {p: digest(REC/p) for p in files}
    hashes.update({p.name: digest(p) for p in out.glob('*.csv')})
    (out/'lock.json').write_text(json.dumps(hashes, sort_keys=True, indent=2)+'\n', 'utf-8',
                                 newline='\n')


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit('E042_LOCAL E044_PREDICTIONS E049_TRAIN FRESH_OUT')
    main(*map(Path, sys.argv[1:]))
