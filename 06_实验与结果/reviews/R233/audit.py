"""R233. Independent read-only reference audit. No fitting. Aggregate outputs only."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
os.environ['OPENCV_OPENCL_RUNTIME'] = 'disabled'

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1] / 'records'
H, W = 1216, 1936
T = np.zeros((H, W), bool)
T[32:1184, 400:1904] = True
CENTER = np.zeros_like(T)
CENTER[320:896, 776:1528] = True
GROUPS = ('stable', 'new', 'exit', 'remain')


def load(path):
    return json.loads(path.read_text('utf-8'))


def checked(path, expected):
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != expected:
            raise ValueError(f'Hash mismatch for {path.name}')
    return path


def arrays(path, *keys):
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[k] for k in keys)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def count(mask):
    return int(np.count_nonzero(mask))


def calibrate(path):
    c = {}
    for line in path.read_text('ascii').splitlines():
        name, *values = line.split()
        c[name.rstrip(':')] = np.array(values, float)
    require(tuple(c['IMAGE_WIDTH_HEIGHT']) == (W, H), 'image size')
    params = []
    for side in ('LEFT', 'RIGHT'):
        params.extend([c['CAMERA_MATRIX_'+side].reshape(3, 3),
                       c['DISTORTION_COEFFICIENTS_'+side]])
    params += [(W, H), c['ROTATION_MATRIX'].reshape(3, 3), c['TRANSLATION_VECTOR']]
    rot, _, pl, pr, *_ = cv.stereoRectify(*params, flags=cv.CALIB_ZERO_DISPARITY, alpha=0)
    scan = np.eye(4)
    scan[:3, :3] = c['CAM_LIDAR_ROTATION'].reshape(3, 3)
    scan[:3, 3] = c['CAM_LIDAR_TRANSLATION']
    rect = np.eye(4)
    rect[:3, :3] = rot
    require(np.array_equal(pl[:, :3], pr[:, :3]) and pr[1, 3] == 0, 'rectification')
    return pl[:, :3], -pr[0, 3], (rect @ np.linalg.inv(scan))[:3], (rect @ scan)[:3]


def nearest(x):
    # The intentionally reversed extrinsics can put a point nearly at infinity.
    # Saturate extreme off-frame coordinates before casting, never to the frame.
    return np.floor(x + 0.5).clip(-1e9, 1e9).astype(np.int32)


def projection(k, fb, transform, hom):
    # Left and right homogeneous image coordinates divided by common depth.
    left = (k @ transform) @ hom
    z = left[2]
    u, v = nearest(left[:2] / z)
    r = nearest((left[0] - fb) / z)
    front = (z > 0) & (v >= 0) & (v < H)
    return u, v, r, z, front & (u >= 0) & (u < W), front & (r >= 0) & (r < W)


def scan_buffers(path, rig):
    k, fb, transform, reverse = rig
    low, high, right = (np.full((H, W), x) for x in (np.inf, -np.inf, np.inf))
    exact = np.full((H, W), -1, np.int32)
    n = positive = both = wrong = 0
    with path.open('rb') as f:
        while block := list(itertools.islice(f, 100000)):
            p = np.loadtxt(block, usecols=(2, 3, 4), ndmin=2)
            require(len(p) == len(block) and np.isfinite(p).all(), 'malformed scan')
            hom = np.vstack((p.T, np.ones(len(p))))
            u, v, r, z, il, ir = projection(k, fb, transform, hom)
            n += len(p)
            positive += count(z > 0)
            both += count(il & ir)
            *_, l2, r2 = projection(k, fb, reverse, hom)
            wrong += count(l2 & r2)
            np.minimum.at(right, (v[ir], r[ir]), z[ir])
            x, y, d = u[il], v[il], z[il]
            np.maximum.at(high, (y, x), d)
            np.minimum.at(low, (y, x), d)
            winners = low[y, x] == d
            exact[y[winners], x[winners]] = r[il][winners]
    stats = dict(points=n, positive=positive, in_both=both, wrong_direction_in_both=wrong)
    return low, high, right, exact, stats


def extremum(a, radius, maximum=False):
    op = cv.dilate if maximum else cv.erode
    size = radius * 2 + 1
    return op(a, np.ones((size, size), np.uint8), borderType=cv.BORDER_REPLICATE)


def occupied(a):
    return cv.boxFilter(np.isfinite(a).astype('uint8'), -1, (9, 9),
                        normalize=False, borderType=cv.BORDER_CONSTANT)


def full_window(mask):
    return cv.erode(mask.astype('uint8'), np.ones((9, 9), np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)


def reference(scan, frozen, rig, vl, vr, expected):
    low, high, right, exact, stats = scan_buffers(scan, rig)
    k, fb = rig[:2]
    z, d, q = arrays(frozen, 'depth_m', 'disparity_px', 'q')
    require(np.array_equal(np.isfinite(low), np.isfinite(z)), 'left occupancy')
    occupied_left = np.isfinite(z)
    gap = float(np.max(abs(z[occupied_left] - low[occupied_left])))
    require(gap < 1e-10 and np.allclose(fb / low[occupied_left], d[occupied_left],
                                      rtol=0, atol=1e-8), 'independent depth/disparity')
    y, x = np.nonzero(T & occupied_left & vl)
    rx = nearest(x - fb / low[y, x])
    legal = (rx >= 0) & (rx < W)
    r = rx.clip(0, W-1)
    visible = legal & vr[y, r] & np.isfinite(right[y, r])
    q2 = np.zeros_like(T)
    q2[y, x] = visible & (low[y, x] <= right[y, r] + .010)
    stats.update(occupied_left=count(occupied_left & vl), roi=count(T), roi_left=len(x),
                 roi_both=count(visible), q=count(q2))
    for key, value in stats.items():
        require(expected[key] == value, key)
    require(np.array_equal(q2, q), 'Q mismatch')
    stats.update(max_depth_delta_m=gap, disparity_min_px=float(d[q].min()),
                 disparity_max_px=float(d[q].max()), outside_range=count(q & ((d < 64) | (d > 367))))
    y, x = np.nonzero(q)
    r = nearest(x - d[y, x])
    e = exact[y, x]
    require(np.all((e >= 0) & (e < W)), 'right point out of frame')
    left_occ, right_occ = occupied(low), occupied(right)
    near_l, near_r = extremum(low, 4), extremum(right, 4)
    depth = low[y, x]
    left_valid, right_valid = full_window(vl), full_window(vr)
    flags = dict(ref_outside=(d[y, x] < 64) | (d[y, x] > 367),
                 patch_invalid=~(left_valid[y, x] & right_valid[y, r]),
                 shifted_right=r != e,
                 behind_exact=depth > right[y, e] + .010,
                 right_gap=abs(depth - right[y, r]) > .010,
                 mixed_left=high[y, x] - depth > .100,
                 near_left=near_l[y, x] < depth - .100,
                 near_right=near_r[y, e] < depth - .100,
                 sparse=(left_occ[y, x] < 9) | (right_occ[y, e] < 9),
                 near_empty=extremum((left_occ == 0).astype('uint8'), 12, True)[y, x] > 0,
                 central=CENTER[y, x])
    flags['locally_consistent'] = ~np.logical_or.reduce(
        [flags[t] for t in ('behind_exact', 'right_gap', 'mixed_left', 'near_left',
                             'near_right', 'sparse')])
    ranges = {}
    for radius, delta in ((4, .020), (12, .050)):
        ranges[radius] = (extremum(low, radius)[y, x] - delta,
                          extremum(high, radius, True)[y, x] + delta)
    stats['q_flags'] = {key: count(mask) for key, mask in flags.items()}
    return stats, q, z[y, x], flags, ranges


def largest(mask, q):
    whole = np.zeros((H, W), np.uint8)
    whole[q] = mask
    _, labels = cv.connectedComponents(whole, connectivity=8)
    return int(np.bincount(labels.ravel())[1:].max(initial=0))


def uniform(z, lo, hi, gross):
    # Entire closed interval must keep the label, also at the strict >1 m boundary.
    if gross:
        return (z < lo - 1) | (z > hi + 1)
    return (z >= hi - 1) & (z <= lo + 1)


def conflicts(a, b, mask):
    return dict(n=count(mask), apart_over2=count(mask & (abs(np.subtract(a, b, dtype=float)) > 2)))


def method_pair(a, b, ref, vl, vr, expected, diag):
    _, q, z, flags, ranges = ref
    flags = flags.copy()
    da, za = a
    db, zb = b
    require(np.array_equal(np.isfinite(da), np.isfinite(db)), 'prediction support')
    y, x = np.nonzero(q)
    good = np.isfinite(da[q])
    invalid = {}
    for method, (d, depth) in zip(('sgbm', 'photo'), (a, b)):
        i, j = np.nonzero(np.isfinite(d))
        r = nearest(j - d[i, j])
        ok = (r >= 0) & (r < W) & vl[i, j] & vr[i, r.clip(0, W-1)]
        invalid[method] = count(~ok)
        require(np.array_equal(np.isfinite(d), np.isfinite(depth)), 'finite depth')
        rq = nearest(x - np.nan_to_num(d[q])).clip(0, W-1)
        flags[method + '_invalid_window'] = ~(full_window(vl)[y, x] & full_window(vr)[y, rq])
    left = za[q].astype(float)
    right = zb[q].astype(float)
    code = 2 * (abs(left - z) > 1) + (abs(right - z) > 1)
    flags.update(sgbm_edge=(da[q] < 65) | (da[q] >= 367),
                 photo_endpoint=(db[q] == 64) | (db[q] == 367),
                 apart_over2=abs(left - right) > 2)
    scores = expected['methods']
    require(count(good) == scores['sgbm']['n'] == scores['photo']['n'], 'S mismatch')
    require(count(good & (code >= 2)) == scores['sgbm']['gross']
            and count(good & ((code % 2) == 1)) == scores['photo']['gross']
            and count(good & (code == 1)) == scores['photo']['new_gross'], 'transition')
    out = dict(invalid_prediction_centers=invalid,
               paired_T=conflicts(za, zb, T & np.isfinite(za)),
               paired_S=conflicts(left, right, good), groups={})
    for idx, name in enumerate(GROUPS):
        mask = good & (code == idx)
        require(count(mask) == diag['groups'][name]['n'], 'group mismatch')
        if not mask.any():
            out['groups'][name] = {'n': 0}
            continue
        row = dict(n=count(mask), **{key: count(mask & f) for key, f in flags.items()})
        inner = mask & ~flags['near_empty']
        if name in ('new', 'remain'):
            row.update(largest=largest(mask, q), largest_inner=largest(inner, q))
        for radius, (lo, hi) in ranges.items():
            fixed = mask & uniform(left, lo, hi, idx >= 2) & uniform(right, lo, hi, idx % 2)
            row[f'fixed_{radius}'] = count(fixed)
            if radius == 12:
                strong = inner & fixed & flags['locally_consistent']
                row['fixed_inner_consistent'] = count(strong)
                if name in ('new', 'remain'):
                    row['largest_fixed_inner_consistent'] = largest(strong, q)
        out['groups'][name] = row
    return out


def audit(polar, init, station):
    src = {item['name']: item['sha256'] for item in load(ROOT/'04_月球数据/polar/slice.json')}
    lock = load(REC/'E042/predictions.json')['views']
    lock44 = load(REC/'E044/predictions.json')['views']
    scores = load(REC/'E042/scores.json')[station]
    target = load(REC/'E044/scores.json')
    diag = load(REC/'E044/diagnosis.json')
    rig = calibrate(checked(polar/'raw/stereo.calibration', src['stereo.calibration']))
    scan = checked(polar/'scans'/f'{station}.xyz', src[station+'.xyz'])
    require(scores['scan_sha256'] == src[station+'.xyz'], 'scan digest')
    frozen = checked(polar/'eval'/f'{station}.npz', scores['reference_sha256'])
    results, depths = {}, []
    for light in (30, 270):
        key = f'{station}_{light}'
        view, test = lock[key], lock44[key]
        require(view['prediction_sha256'] == test['sgbm_sha256']
                and view['input_sha256'] == test['input_sha256'], 'prediction digest')
        name = key + '.npz'
        cam = checked(polar/'run/inputs'/name, view['input_sha256'])
        vl, vr, t, k, base = arrays(cam, 'valid_left', 'valid_right', 'roi', 'K', 'baseline_m')
        require(np.array_equal(T, t) and np.allclose(k, rig[0])
                and abs(k[0, 0] * base.item() - rig[1]) < 1e-10, 'camera mismatch')
        if light == 30:
            ref = reference(scan, frozen, rig, vl, vr, scores)
            first = vl, vr
        else:
            require(np.array_equal(vl, first[0]) and np.array_equal(vr, first[1]), 'masks')
        a = checked(polar/'run/predictions'/name, view['prediction_sha256'])
        b = checked(init/'predictions'/name, test['prediction_sha256'])
        pair = [arrays(p, 'disparity_px', 'depth_m') for p in (a, b)]
        results[key] = method_pair(*pair, ref, vl, vr, target[key], diag[key])
        depths.append([p[1].astype(float) for p in pair])
    common = {}
    for method, z1, z2 in zip(('sgbm', 'photo'), *depths):
        valid = np.isfinite(z1) & np.isfinite(z2)
        common[method] = dict(T=conflicts(z1, z2, T & valid),
                              Q=conflicts(z1, z2, ref[1] & valid))
    return dict(scan=ref[0], views=results, across_lights=common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('polar', type=Path)
    parser.add_argument('init', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = dict(numpy=np.__version__, opencv=cv.__version__)
    for station in 'ABC':
        result[station] = audit(args.polar, args.init, station)
        print(station, result[station]['scan']['q'], flush=True)
    dest = HERE/'summary.json'
    if args.write:
        with dest.open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    else:
        require(result == load(dest), 'aggregate replay mismatch')
        print('Reproduced all aggregate fields')


if __name__ == '__main__':
    main()
