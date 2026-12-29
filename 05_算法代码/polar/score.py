"""Project Faro points and score already frozen predictions. No model fitting."""
import argparse
import itertools
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fetch import INDEX, ROOT, digest
from geometry import SIZE, VIEWS, calib_file, rig_from_file, roi
from stereo import gray8

FROZEN = ROOT / '06_实验与结果/records/E042/predictions.json'
H, W = SIZE[::-1]


def project(rectified, rig):
    x, y, z = rectified.T
    k = rig.K
    with np.errstate(divide='ignore', invalid='ignore'):
        u = k[0, 0] * x / z + k[0, 2]
        v = k[1, 1] * y / z + k[1, 2]
        ur = u - k[0, 0] * rig.baseline_m / z
    return u, v, ur, z


def inside(u, v, z):
    return (z > 0) & (v >= -0.5) & (v < H-0.5) & (u >= -0.5) & (u < W-0.5)


def nearest(p):
    return np.floor(p + 0.5).astype(np.int32)


def accumulate(buffer, u, v, z, ok):
    np.minimum.at(buffer, (nearest(v[ok]), nearest(u[ok])), z[ok])


def check_distortion(raw_left, rig, pixel_targets):
    # Re-project through the supplied two physical, distorted cameras.
    raw_right = raw_left @ rig.rotation.T + rig.translation
    worst = 0.0
    for i, xyz in enumerate((raw_left, raw_right)):
        k, d = rig.intrinsics[i], rig.distortion[i]
        uv, _ = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)
        back = cv.undistortPoints(uv, k, d, R=rig.rectify[i], P=rig.K)
        worst = max(worst, float(np.linalg.norm(back[:, 0] - pixel_targets[i], axis=1).max()))
    return worst


def scan_chunks(path):
    with path.open('rb') as f:
        while lines := list(itertools.islice(f, 150000)):
            chunk = np.loadtxt(lines, ndmin=2)
            if chunk.shape != (len(lines), 6) or not np.isfinite(chunk).all():
                raise ValueError(f'Malformed scan {path.name}')
            yield chunk[:, 2:5]


def make_reference(path, rig, calibration, vl, vr):
    rotation = calibration['CAM_LIDAR_ROTATION'].reshape(3, 3)
    translation = calibration['CAM_LIDAR_TRANSLATION']
    inverse = np.linalg.inv(rotation)
    left = np.full((H, W), np.inf)
    right = np.full_like(left, np.inf)
    n = positive = both = wrong = checks = 0
    closure = 0.
    for xyz in scan_chunks(path):
        n += len(xyz)
        # Column-vector convention in the protocol, points stored as rows.
        raw = (xyz - translation) @ inverse.T
        u, v, ur, z = project(raw @ rig.rectify[0].T, rig)
        positive += int((z > 0).sum())
        il, ir = inside(u, v, z), inside(ur, v, z)
        accumulate(left, u, v, z, il)
        accumulate(right, ur, v, z, ir)
        both += int((il & ir).sum())
        subsample = np.flatnonzero(il & ir)[::127]
        if subsample.size:
            targets = tuple(np.column_stack((x[subsample], v[subsample])) for x in (u, ur))
            err = check_distortion(raw[subsample], rig, targets)
            closure = max(closure, err)
            checks += subsample.size
        a, b, c, w = project((xyz @ rotation.T + translation) @ rig.rectify[0].T, rig)
        wrong += int((inside(a, b, w) & inside(c, b, w)).sum())
    left[~np.isfinite(left)] = np.nan
    d = rig.K[0, 0] * rig.baseline_m / left
    occupied = np.isfinite(left) & vl
    candidate = roi() & occupied
    y, x = np.where(candidate)
    rx = nearest(x - d[y, x])
    valid = (rx >= 0) & (rx < W)
    rx, y, x = (a[valid] for a in (rx, y, x))
    visible = vr[y, rx] & np.isfinite(right[y, rx])
    q = np.zeros_like(candidate)
    q[y, x] = visible & (left[y, x] <= right[y, rx] + .010)
    stats = dict(points=n, positive=positive, in_both=both, in_both_fraction=both/n,
                 wrong_direction_in_both=wrong, closure_n=int(checks),
                 closure_max_px=closure if checks else None, occupied_left=int(occupied.sum()),
                 roi=int(roi().sum()), roi_left=int(candidate.sum()),
                 roi_both=int(visible.sum()), q=int(q.sum()))
    return dict(depth_m=left, disparity_px=d, q=q), stats


def patches(gray, u, v):
    offsets = np.arange(-4, 5, dtype=np.float32)
    mx = u.astype(np.float32)[:, None] + np.tile(offsets, 9)
    my = v.astype(np.float32)[:, None] + np.repeat(offsets, 9)
    # remap uses signed short internally for the destination dimensions.
    chunks = [cv.remap(gray.astype(np.float32), mx[i:i+20000], my[i:i+20000], cv.INTER_LINEAR)
              for i in range(0, len(mx), 20000)]
    values = np.concatenate(chunks).astype(np.float64)
    return values - values.mean(axis=1, keepdims=True)


def photometric_check(inputs, ref):
    y, x = np.where(ref['q'][::8, ::8])
    y, x = y*8, x*8
    xr = x - ref['disparity_px'][y, x]
    valid = (xr >= 13) & (xr <= W-14) & (x >= 13) & (x <= W-14) & (y >= 13) & (y <= H-14)
    if not valid.any():
        return {'n': 0, 'pass': False}
    x, xr, y = x[valid], xr[valid], y[valid]
    a = patches(gray8(inputs['left']), x, y)
    b = gray8(inputs['right'])
    length = np.linalg.norm(a, axis=1)
    keep = length >= 4 * 9
    scores = []
    for offset in (-8, 0, 8):
        other = patches(b, xr + offset, y)
        denominator = length * np.linalg.norm(other, axis=1)
        keep &= denominator > 0
        with np.errstate(invalid='ignore', divide='ignore'):
            scores.append((a * other).sum(axis=1) / denominator)
    if not keep.any():
        return {'n': 0, 'pass': False}
    medians = [float(np.median(s[keep])) for s in scores]
    return {'n': int(keep.sum()), 'median_zncc_minus8_zero_plus8': medians,
            'pass': bool(keep.sum() >= 500 and medians[1] > max(medians[0], medians[2]))}


def errors(ref, pred, mask, constant, fb):
    if not mask.any():
        return None
    z, d = ref['depth_m'][mask], ref['disparity_px'][mask]
    if constant is None:
        dz = (pred['depth_m'][mask] - z) * 1e3
        dd = pred['disparity_px'][mask] - d
    else:
        dz = (fb / constant - z) * 1e3
        dd = constant - d
    return dict(n=int(mask.sum()), bias_mm=float(dz.mean()), mae_mm=float(np.abs(dz).mean()),
                rmse_mm=float(np.sqrt((dz**2).mean())), median_abs_mm=float(np.median(abs(dz))),
                p95_abs_mm=float(np.percentile(abs(dz), 95)),
                median_abs_disparity_px=float(np.median(abs(dd))))


def verify(run, calibration):
    frozen = json.loads(FROZEN.read_text(encoding='utf8'))
    items = {e['name']: e for e in json.loads(INDEX.read_text(encoding='utf8'))}
    if digest(calibration) != items['stereo.calibration']['sha256']:
        raise ValueError('Calibration changed')
    for key in VIEWS:
        lock = frozen['views'][key]
        for role in ('input', 'prediction'):
            if digest(run / (role + 's') / f'{key}.npz') != lock[role + '_sha256']:
                raise ValueError(f'{role} mismatch: {key}')
    return items, frozen['views']


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def score(run, calibration, scans, out):
    items, locked = verify(run, calibration)
    out.mkdir(parents=True)
    rig = rig_from_file(calibration)
    fb = rig.K[0, 0] * rig.baseline_m
    stats = {}
    for pose in 'ABC':
        path = scans / f'{pose}.xyz'
        sha = digest(path)
        if sha != items[path.name].get('sha256', sha):
            raise ValueError(f'Wrong scan: {pose}')
        pair = [k for k in VIEWS if k[0] == pose]
        inputs = {k: read(run / 'inputs' / (k + '.npz')) for k in pair}
        pred = {k: read(run / 'predictions' / (k + '.npz')) for k in pair}
        first = inputs[pair[0]]
        ref, t = make_reference(path, rig, calib_file(calibration),
                                first['valid_left'], first['valid_right'])
        np.savez(out / f'{pose}.npz', **ref)
        t.update(scan_sha256=sha, reference_sha256=digest(out / f'{pose}.npz'), views={})
        t['geometry_pass'] = (t['in_both_fraction'] >= .70 and t['closure_n'] > 0
                              and t['closure_max_px'] <= .05 and t['q'] >= 10000)
        valid = {k: ref['q'] & np.isfinite(pred[k]['depth_m']) for k in pair}
        joint = valid[pair[0]] & valid[pair[1]]
        for key in pair:
            own = errors(ref, pred[key], valid[key], None, fb)
            common = errors(ref, pred[key], joint, None, fb)
            constant = locked[key]['median_disparity_roi_px']
            flat = errors(ref, pred[key], valid[key], constant, fb)
            photo = photometric_check(inputs[key], ref)
            n = int(valid[key].sum())
            coverage = n / t['q'] if t['q'] else None
            entry = dict(photometry=photo, predicted_in_q=n, coverage=coverage, sgbm=own,
                         constant_disparity=flat, both_lights=common)
            entry['pass'] = (t['geometry_pass'] and photo['pass'] and coverage >= .5
                             and own['median_abs_disparity_px'] <= 2)
            t['views'][key] = entry
        print(pose, t, flush=True)
        stats[pose] = t
    (out / 'scores.json').write_text(json.dumps(stats, indent=2, allow_nan=False)
                                     + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'calibration', 'scans', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.run, args.calibration, args.scans, args.out)
