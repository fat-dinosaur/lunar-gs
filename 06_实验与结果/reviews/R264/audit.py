"""R264. T11 photos only. See PLAN.md for fixed match and comparison rules."""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from camera import camera_from_a, epipolar_px, project, relative, unproject

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / '06_实验与结果/records/E042'
sys.path.insert(0, str(ROOT / '05_算法代码/polar'))
from fetch import INDEX, digest
from geometry import SIZE, rig_from_file
from poses import features
from stereo import gray8

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(42)


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(path.name)
    return path


def match(a, b):
    def links(src, dst):
        if src is None or dst is None or len(dst) < 2:
            return {}
        return {m.queryIdx: m.trainIdx for m, n in cv.BFMatcher(cv.NORM_L2).knnMatch(src, dst, k=2)
                if m.distance < .75 * n.distance}
    forward, reverse = links(a, b), links(b, a)
    return np.array([(i, j) for i, j in forward.items() if reverse.get(j) == i],
                    dtype=int).reshape(-1, 2).T


def occupied(uv):
    xy = np.floor(uv * [8, 6] / SIZE).astype(int)
    ok = ((xy >= 0) & (xy < [8, 6])).all(axis=1)
    return len(np.unique(xy[ok], axis=0)), int((~ok).sum())


def metrics(err, gate):
    # Linear quantiles, including invalid predictions as +inf.
    ordered = np.sort(np.where(np.isfinite(err), err, np.inf))

    def percentile(p):
        if not len(ordered):
            return ''
        t = (len(ordered) - 1) * p
        i, j = int(t), int(np.ceil(t))
        if not np.isfinite(ordered[j]):
            return 'inf'
        return round(float(ordered[i] + (t - i) * (ordered[j] - ordered[i])), 6)

    return dict(n=len(err), median_px=percentile(.5), p90_px=percentile(.9),
                within=int((err <= gate).sum()), invalid=int((~np.isfinite(err)).sum()))


def epipolar_row(a, b, mat, k):
    err = epipolar_px(a, b, mat, k)
    ga, oa = occupied(a)
    gb, ob = occupied(b)
    return dict(**metrics(err, 2), grid_src=ga, grid_dst=gb, outside_src=oa, outside_dst=ob,
                grid2_src=occupied(a[err <= 2])[0], grid2_dst=occupied(b[err <= 2])[0])


def reprojection_row(a, b, depth, mat, k):
    good = np.isfinite(depth) & (depth > 0)
    uv, z = project(unproject(a[good], depth[good], k), mat, k)
    err = np.linalg.norm(uv - b[good], axis=1)
    return dict(matches=len(a), missing=int((~good).sum()), behind=int((z <= 0).sum()),
                **metrics(err, 3))


def sample(depth, uv):
    xy = np.rint(uv).astype(int)
    ok = ((xy >= 0) & (xy < SIZE)).all(axis=1)
    out = np.full(len(xy), np.nan)
    out[ok] = depth[xy[ok, 1], xy[ok, 0]]
    return out


def stereo_depth(left, right, fb, links):
    i, j = links
    disparity = left[i, 0] - right[j, 0]
    depth = np.full(len(left), np.nan)
    pos = disparity > 0
    depth[i[pos]] = fb / disparity[pos]
    return depth, dict(stereo_matches=len(i), positive=int(pos.sum()),
                       **metrics(abs(left[i, 1] - right[j, 1]), 2))


def views(path, rig, locks, hashes, lamp, branch):
    points, desc, depth, checks = {}, {}, {}, []
    for station in 'ABC':
        key = station + '_' + lamp
        lock = locks[key]
        inputs = verified(path / 'run/inputs' / (key + '.npz'), lock['input_sha256'])
        pred = verified(path / 'run/predictions' / (key + '.npz'), lock['prediction_sha256'])
        with np.load(inputs, allow_pickle=False) as data, np.load(pred, allow_pickle=False) as p:
            np.testing.assert_array_equal(data['K'], rig.K)
            np.testing.assert_equal(data['baseline_m'].item(), rig.baseline_m)
            depth[station] = p['depth_m']
            np.testing.assert_allclose(depth[station], rig.K[0, 0] * rig.baseline_m / p['disparity_px'],
                                       rtol=1e-6, atol=0, equal_nan=True)
            for index, side in enumerate('LR'):
                if branch == 'raw':
                    name = key + '_' + side + '.png'
                    raw = cv.imread(str(verified(path / 'raw' / name, hashes[name])), cv.IMREAD_UNCHANGED)
                    xy, descriptor = features(gray8(raw), rig.K, False)
                else:
                    xy, descriptor = features(gray8(data[['left', 'right'][index]]), rig.K, True)
                points[station + side], desc[station + side] = xy, descriptor
    pairs = {(s + eye, t + eye): match(desc[s + eye], desc[t + eye])
             for s, t in ('AB', 'AC', 'BC') for eye in 'LR'}
    if branch == 'raw':
        binocular = {s: match(desc[s + 'L'], desc[s + 'R']) for s in 'ABC'}
        for name, xy in points.items():
            idx = 'LR'.index(name[1])
            points[name] = cv.undistortPoints(xy[:, None], rig.intrinsics[idx], rig.distortion[idx],
                                              R=rig.rectify[idx], P=rig.K).reshape(-1, 2)
        for station in 'ABC':
            key = station + '_' + lamp
            sparse, row = stereo_depth(points[station + 'L'], points[station + 'R'],
                                       rig.K[0, 0] * rig.baseline_m, binocular[station])
            depth[station + 'sparse'] = sparse
            checks.append(dict(view=key, **row))
    return points, pairs, depth, checks


def hypotheses(poses, src, dst, side, lamp, baseline):
    other = {'30': '270', '270': '30'}[lamp]
    for model in ('other', 'pooled', 'inverse', 'scale80'):
        stations = []
        for station in (src, dst):
            mat = camera_from_a(poses, station, 'L', 'pooled' if model == 'pooled' else other,
                                baseline)
            if model == 'inverse':
                mat = np.linalg.inv(mat)
            if model == 'scale80':
                mat[:3, 3] *= .8
            if side == 'R':
                mat[0, 3] -= baseline
            stations.append(mat)
        yield model, relative(*stations)


def compare(poses, rig, data, pairs, depths, lamp, branch, pair, side, epi, repro):
    s, t = pair
    i, j = pairs[s + side, t + side]
    a, b = data[s + side][i], data[t + side][j]
    for model, mat in hypotheses(poses, s, t, side, lamp, rig.baseline_m):
        tag = dict(branch=branch, lamp=lamp, model=model)
        epi.append(dict(**tag, pair=pair, eye=side, **epipolar_row(a, b, mat, rig.K)))
        if side == 'R':
            continue
        for direction, x, y, idx, m in ((pair, a, b, i, mat), (pair[::-1], b, a, j, np.linalg.inv(mat))):
            station = direction[0]
            sources = {'sgbm': sample(depths[station], x)}
            if branch == 'raw':
                sources['sparse'] = depths[station + 'sparse'][idx]
                sources['sgbm_common'] = np.where(np.isfinite(sources['sparse']), sources['sgbm'], np.nan)
                sources['sparse_common'] = np.where(np.isfinite(sources['sgbm']), sources['sparse'], np.nan)
            for method, z in sources.items():
                repro.append(dict(**tag, direction=direction, depth=method,
                                  **reprojection_row(x, y, z, m, rig.K)))


def export(out, name, rows):
    with (out / name).open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(path, out):
    poses = json.loads(verified(RECORD / 'poses.json',
        'cd051b7c8348f65cd32e817e999a22b27f1a94d14030e7d0b9fb8658982a0bf1').read_bytes())
    locks = json.loads(verified(RECORD / 'predictions.json',
        '9f772fe01dcba22b5c5acb1c9a2229905c0a6177a1e7101d817e24ec07b7df0a').read_bytes())['views']
    hashes = {e['name']: e['sha256'] for e in json.loads(INDEX.read_bytes())
              if e['name'].endswith(('.png', '.calibration'))}
    rig = rig_from_file(verified(path / 'raw/stereo.calibration', hashes['stereo.calibration']))
    print(cv.__version__, np.__version__, cv.getNumThreads(), cv.ocl.useOpenCL(), flush=True)
    epi, repro, stereo = [], [], []
    for branch in ('raw', 'overhead'):
        for lamp in ('30', '270'):
            images, pairs, depths, checks = views(path, rig, locks, hashes, lamp, branch)
            stereo.extend(checks)
            for pair in ('AB', 'AC', 'BC'):
                for side in 'LR':
                    compare(poses, rig, images, pairs, depths, lamp, branch, pair, side, epi, repro)
            print(branch, lamp, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    export(out, 'epipolar.csv', epi)
    export(out, 'reprojection.csv', repro)
    export(out, 'stereo.csv', stereo)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('polar', type=Path, help='E042 root containing raw and run')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.polar, args.out)
