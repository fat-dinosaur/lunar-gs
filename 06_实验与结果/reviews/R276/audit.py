"""R276. Measured rectified T11 image contrasts and preselected apparatus outlines."""
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R267 = HERE.parent/'R267'
E044 = HERE.parents[1]/'records'/'E044'
CODE = ROOT/'05_算法代码'/'polar_init'
sys.path.insert(0, str(CODE))
import predict as e

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
SHAPE = 1216, 1936
DELTA = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def normalized(path):
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def table(name):
    with (HERE/name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        tab = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        tab.writeheader()
        tab.writerows(rows)


def count(mask):
    return int(np.count_nonzero(mask))


def summary(x):
    return round(float(np.median(x)), 6) if len(x) else ''


def size(x, y, factor=1):
    return len(np.unique((y//factor)*SHAPE[1]+(x//factor)))


def camera(src, info, pair):
    name = pair+'.npz'
    path = src/'inputs'/name
    need(digest(path) == info[pair]['input_sha256'], name)
    with np.load(path, allow_pickle=False) as p:
        cam = {k: p[k] for k in ['left', 'right', 'K', 'baseline_m', 'valid_left', 'valid_right']}
    for eye in ['left', 'right']:
        img, m = cam[eye], cam['valid_'+eye]
        need(img.shape == m.shape == SHAPE and m.dtype == np.bool_, eye)
        need(img.dtype == np.uint16 and img.max() <= 4095, 'DN')
    return cam


def points(src, pred, out, cam, info, lock):
    # Restore subpixels only at already selected E044 locations, verify the FULL R267 result.
    key = 'B_270'
    origin = src/'predictions'/(key+'.npz')
    final = pred/(key+'.npz')
    need(digest(origin) == info[key]['sgbm_sha256'], 'E042 disparities')
    need(digest(final) == info[key]['prediction_sha256'], 'E044 prediction')
    with np.load(origin, allow_pickle=False) as p, np.load(final, allow_pickle=False) as q:
        d, keep, border = p['disparity_px'], q['anchor'], q['reverse_border']
    seed = e.peaks(e.gray8(cam['left']), e.gray8(cam['right']), cam['valid_left'],
                   cam['valid_right'], d, keep, border)
    path = out/'B_270_seed.npz'
    np.savez(path, seed=seed)
    need(np.array_equal(np.isfinite(seed), keep), 'anchor mask')
    need(digest(path) == lock['files'][path.name], 'R267 seed hash')
    crop = seed[307:563, 430:684]
    y, x = np.nonzero(np.isfinite(crop))
    d = crop[y, x].astype(float)
    x += 430
    y += 307
    high = d >= 256
    need((count(high), count(~high), x[high].min(), x[high].max(), y[high].min(),
          y[high].max(), d[high].min(), d[high].max()) ==
         (1983, 55, 430, 683, 307, 562, 275.25, 311.5625), 'R267 support')
    return {k: (x[m], y[m], d[m]) for k, m in [('high', high), ('local', ~high)]}


def patches(im, m, x, y):
    h, w = im.shape
    need((x.min() >= 8 and x.max()+8 < w and y.min() >= 8 and y.max()+8 < h), 'frame')
    pos = y-8, x-8
    p = sliding_window_view(im, (17, 17))[pos].reshape(len(x), -1).astype(float)
    valid = sliding_window_view(m, (17, 17))[pos].all((1, 2))
    p -= p.mean(axis=1)[:, None]
    norm = np.sqrt(np.einsum('ij,ij->i', p, p))
    ok = valid & (norm > 1.e-8)
    p[~ok] = np.nan
    return p/np.where(ok, norm, 1.)[:, None]


def one_eye(src, tgt, eye, x, y, du, dv):
    a = patches(src[eye], src['valid_'+eye], x, y)

    def zncc(i, j):
        b = patches(tgt[eye], tgt['valid_'+eye], x+du+i, y+dv+j)
        return np.einsum('ij,ij->i', a, b)

    field = np.stack([zncc(i, j) for i in range(-2, 3) for j in range(-2, 3)])
    center = field[12]
    off = np.maximum.reduce([zncc(i*8, j*8) for i, j in DELTA[1:]])
    best = field.max(axis=0)
    exact = (center >= .75) & (center-off >= .08)
    loose = best >= .75
    known = np.isfinite(center+off+best)
    need(np.all(~exact | loose | ~known), 'nested detections')
    return known, exact & known, loose & known, center, best


def pair_test(src, tgt, high, sun, dest, du, dv):
    x, y, d = high
    r = np.floor(x-d+.5).astype(int)
    lk, le, ll, lc, lb = one_eye(src, tgt, 'left', x, y, du, dv)
    rk, re, rl, rc, rb = one_eye(src, tgt, 'right', r, y, du, dv)
    ok, exact, loose = lk & rk, le & re, ll & rl
    row = dict(sun=sun, dest=dest, dx=du, dy=dv, n=len(x), both_valid=count(ok),
               exact_L=count(le), exact_R=count(re), exact=count(exact),
               loose_L=count(ll), loose_R=count(rl), loose=count(loose),
               med_L=summary(lc[ok]), med_R=summary(rc[ok]), med_best_L=summary(lb[ok]),
               med_best_R=summary(rb[ok]), exact_blocks=size(x[exact], y[exact], 16),
               loose_blocks=size(x[loose], y[loose], 16))
    return row, (ok, exact, loose)


def station_test(src, info, source, high, sun):
    x, y, d = high
    detected = {}
    rows = []
    for dest in ['A', 'C', 'self']:
        if dest == 'self':
            target = {**source, **{eye: 1.5*source[eye]+23. for eye in ('left', 'right')}}
        else:
            target = camera(src, info, f'{dest}_{sun}')
        for field in ['K', 'baseline_m']:
            need(np.array_equal(source[field], target[field]), 'sensor geometry')
        for i, j in (DELTA[:1] if dest == 'self' else DELTA):
            row, masks = pair_test(source, target, high, sun, dest, i*32, j*32)
            rows.append(row)
            if not i and not j:
                detected[dest] = masks
        del target
    a, c = detected['A'], detected['C']
    ok, exact, loose = detected['self']
    need(np.array_equal(ok, loose), 'positive control')
    possible = a[2] | c[2] | ~a[0] | ~c[0]
    result = dict(sun=sun, n=len(x), left_unique=size(x, y),
                  right_unique=size(np.floor(x-d+.5).astype(int), y), blocks=size(x, y, 16),
                  valid_both=count(a[0] & c[0]), strict_either=count(a[1] | c[1]),
                  strict_both=count(a[1] & c[1]), loose_either=count(a[2] | c[2]),
                  loose_both=count(a[2] & c[2]), possible=count(possible),
                  possible_blocks=size(x[possible], y[possible], 16))
    return rows, result

def rectangles(data):
    rows, detail = [], []
    parts = table('parts.csv')
    for group, (x, y, d) in data.items():
        for margin in (0, 4, 8):
            left = np.zeros(len(x), bool)
            right = left.copy()
            far = left.copy()
            matches = {s: left.copy() for s in (0, -32, 32)}
            for part in parts:
                name = part['name']
                lo, hi, a, b, c, f = (int(part[k]) for k in
                                      ('ymin', 'ymax', 'Lmin', 'Lmax', 'Rmin', 'Rmax'))
                on = (y >= lo-margin) & (y <= hi+margin)
                l = on & (x >= a-margin) & (x <= b+margin)
                r = on & (x-d >= c-margin) & (x-d <= f+margin)
                ff = l & (x-192 <= f+margin) & (x-64 >= c-margin)
                left |= l
                right |= r
                far |= ff
                for shift in matches:
                    matches[shift] |= l & (x-d-shift >= c-margin) & (x-d-shift <= f+margin)
                if margin == 4:
                    detail.append(dict(group=group, name=name, left=count(l), right=count(r),
                                       pair=count(l & r), far=count(ff), exclusive=count(l & r & ~ff)))
            p = matches[0]
            ex = p & ~far
            both = left & right
            need(np.all(~p | both), 'same component rule')
            rows.append(dict(group=group, margin=margin, n=len(x), left=count(left), right=count(right),
                             both=count(both), paired=count(p), far=count(far), exclusive=count(ex),
                             minus32=count(matches[-32]), plus32=count(matches[32]),
                             blocks=size(x, y, 16), paired_blocks=size(x[p], y[p], 16),
                             exclusive_blocks=size(x[ex], y[ex], 16)))
    return rows, detail


def edge_detection(cam, eye, u, v, sign, shift):
    x = np.floor(u+.5).astype(int)[:, None]+np.arange(-5, 6)+shift
    y = v[:, None]
    valid = cam['valid_'+eye]
    image = cam[eye]
    ok = valid[y, x+2] & valid[y, x-2]
    need(np.all(ok), 'edge mask')
    slope = sign*(image[y, x+2].astype(int)-image[y, x-2])
    at = np.arange(len(x)), np.argmax(slope, axis=1)
    return x[at], slope[at]


def edges(cam, fb):
    out = []
    for edge in table('edges.csv'):
        a, b = int(edge['v0']), int(edge['v1'])
        y = np.arange(a, b+1)
        for shift in (0, -16, 16):
            detected = []
            for key, eye in [('L', 'left'), ('R', 'right')]:
                x = np.linspace(int(edge['x'+key+'0']), int(edge['x'+key+'1']), len(y))
                detected.append(edge_detection(cam, eye, x, y, int(edge['sign']), shift))
            (u, s), (r, t) = detected
            keep = (s >= 10) & (t >= 10)
            d = (u-r)[keep]
            q = [round(float(i), 3) for i in np.quantile(d, [.25, .5, .75])] if len(d) else ['']*3
            out.append(dict(name=edge['name'], group=edge['group'], shift=shift, n=len(y),
                            valid=count(keep), readable=int(2*count(keep) >= len(y)),
                            med_delta_L=summary(s), med_delta_R=summary(t), q25_d=q[0],
                            median_d=q[1], q75_d=q[2], z_m=round(fb/q[1], 6) if q[1] else ''))
    return out


def run(src, pred, out):
    out.mkdir(parents=True, exist_ok=False)
    lock = read(R267/'freeze.json')
    info_path = E044/'predictions.json'
    need(digest(info_path) == lock['inputs'], 'E044 input manifest')
    info = read(info_path)['views']
    source = camera(src, info, 'B_270')
    fb = float(source['K'][0, 0]*source['baseline_m'])
    data = points(src, pred, out, source, info, lock)
    first = camera(src, info, 'B_30')
    for field in ('K', 'baseline_m'):
        need(np.array_equal(source[field], first[field]), field)
    pairs, detail = rectangles(data)
    line = edges(first, fb)
    names = {'pairs.csv': pairs, 'parts_eval.csv': detail, 'line.csv': line,
             'fixed.csv': [], 'joint.csv': []}
    for sun, photo in [(270, source), (30, first)]:
        controls, joint = station_test(src, info, photo, data['high'], sun)
        names['fixed.csv'].extend(controls)
        names['joint.csv'].append(joint)
        print(joint, flush=True)
    for name, rows in names.items():
        write(out/name, rows)
    checks = {name: normalized(out/name) for name in names}
    for name in ('PLAN.md', 'ADDENDUM.md', 'parts.csv', 'edges.csv', 'audit.py'):
        checks[name] = normalized(HERE/name)
    report = dict(numpy=np.__version__, opencv=cv.__version__, fb_px_m=fb,
                  manifest=lock['inputs'], seed=lock['files']['B_270_seed.npz'],
                  sha256=checks, peaks_sha256=normalized(CODE/'predict.py'))
    (out/'lock.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n',
                                 encoding='utf8', newline='\n')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
