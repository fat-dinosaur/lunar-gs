"""E044 post-hoc diagnostics. Read only previously frozen pairs and references."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from archive import SOURCE, load, signature, write_json
from predict import RADII, gray8
from score import read


def conflict(d, u, v, ref):
    # Use float64 subtraction before nearest-integer rasterization, as for Q.
    y, x = np.where(np.isfinite(d))
    xr = np.floor(x - d[y, x] + .5).astype('int32')
    largest = np.zeros_like(d)
    np.maximum.at(largest, (y, xr), d[y, x])
    right = np.floor(u - ref + .5).astype('int32')
    return largest[v, right] > ref + 1.5


def patch(image, x, y):
    step = np.arange(-4, 5, dtype='float32')
    mx = x.astype('float32')[:, None] + np.tile(step, 9)
    my = y.astype('float32')[:, None] + np.repeat(step, 9)
    data = cv.remap(image, mx, my, cv.INTER_LINEAR).astype('float64')
    data -= data.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(data, axis=1)
    return data / np.maximum(norm[:, None], 1e-10), norm


def photometry(cam, u, v, shifts):
    left, right = gray8(cam['left']).astype('float32'), gray8(cam['right']).astype('float32')
    good, values = [], []
    for start in range(0, len(u), 16000):
        ids = slice(start, start + 16000)
        x, y = u[ids], v[ids]
        a, norm = patch(left, x, y)
        ok = norm >= 36
        scores = []
        for d in shifts:
            b, length = patch(right, x - d[ids], y)
            ok &= length > 0
            scores.append((a*b).sum(axis=1))
        values.append(np.column_stack(scores))
        good.append(ok)
    return np.concatenate(good), np.vstack(values)


def examine(cam, raw, main, ref, expected):
    v, u = np.where(ref['q'] & np.isfinite(raw['depth_m']))
    radius = main['radius_px'][v, u]
    raw_d, main_d, target = [s['disparity_px'] for s in (raw, main, ref)]
    before, after = [1000 * (s['depth_m'][v, u] - ref['depth_m'][v, u]) for s in (raw, main)]
    a, b = abs(before), abs(after)
    old, new = a > 1000, b > 1000
    by_radius = {}
    for r in (0, *RADII):
        here = radius == r
        by_radius[str(r)] = dict(n=int(here.sum()), gross=int(old[here].sum()),
            remain=int((here & old & new).sum()), new=int((here & ~old & new).sum()),
            rescued100=int((here & old & (b <= 100)).sum()),
            mae_mm=[float(z[here].mean()) for z in (a, b)] if here.any() else None)
    flags = [conflict(d, u, v, target[v, u]) for d in (raw_d, main_d)]
    grid = (u % 4 == 0) & (v % 4 == 0)
    x, y = u[grid], v[grid]
    good, zncc = photometry(cam, x, y, [d[y, x] for d in (raw_d, main_d, target)])
    groups = {}
    for name, select in [('stable', ~old & ~new), ('new', ~old & new),
                         ('remain', old & new), ('exit', old & ~new)]:
        sample = select[grid]
        usable = sample & good
        groups[name] = dict(n=int(select.sum()), closer=[int((z[select] < 0).sum())
                            for z in (before, after)], conflict=[int(f[select].sum()) for f in flags],
                            sampled=int(sample.sum()), usable=int(usable.sum()),
                            zncc=np.median(zncc[usable], axis=0).tolist() if usable.any() else None)
    s = expected['methods']
    if (sum(r['n'] for r in by_radius.values()) != s['sgbm']['n']
            or groups['new']['n'] != s['photo']['new_gross']
            or groups['remain']['n'] + groups['exit']['n'] != s['sgbm']['gross']
            or groups['remain']['n'] + groups['new']['n'] != s['photo']['gross']
            or sum(r['rescued100'] for r in by_radius.values()) != s['photo']['rescued100']):
        raise ValueError('Mismatch with frozen scores')
    return dict(radii=by_radius, groups=groups)


def run(src, out, reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    old = load(SOURCE.parent / 'E042/scores.json')
    scores = load(SOURCE / 'scores.json')
    result = {}
    for key, item in load(SOURCE / 'predictions.json')['views'].items():
        name = key + '.npz'
        files = [(src / 'inputs' / name, item['input_sha256']),
                 (src / 'predictions' / name, item['sgbm_sha256']),
                 (out / 'predictions' / name, item['prediction_sha256']),
                 (reference / (key[0] + '.npz'), old[key[0]]['reference_sha256'])]
        if any(signature(path) != expected for path, expected in files):
            raise ValueError(key)
        result[key] = examine(*(read(path) for path, _ in files), scores[key])
    write_json(dest, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('e042_run', 'e044_run', 'e042_eval', 'dest'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.e042_run, args.e044_run, args.e042_eval, args.dest)
