"""Exploratory cross-station registration using only image features and SGBM depths."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fetch import ROOT, digest
from geometry import SIZE
from stereo import gray8

RECORD = ROOT / '06_实验与结果/records/E042'


def features(image, k, overhead):
    # The homography proposes feature matches. It never supplies the final XYZ.
    mask = None
    if overhead:
        angle = np.deg2rad(23)
        c, s = np.cos(angle), np.sin(angle)
        ground = np.array([[.002, 0, -2], [0, 0, 1.346], [0, -.002, 5.54]])
        h = k @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ ground
        flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        mask = cv.warpPerspective(np.full_like(image, 255), h, (2000, 2000), flags=flags)
        mask = cv.erode(mask, np.ones((31, 31), np.uint8))
        image = cv.warpPerspective(image, h, (2000, 2000), flags=flags)
    detector = cv.SIFT_create(nfeatures=5000, contrastThreshold=.01)
    kp, desc = detector.detectAndCompute(image, mask)
    points = np.array([pt.pt for pt in kp])
    if overhead:
        points = cv.perspectiveTransform(points[None], h)[0]
    return points, desc


def unproject(uv, z, k):
    return (np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(k).T) * z[:, None]


def candidates(src, dst, depth, k, overhead):
    a, da = features(src, k, overhead)
    b, db = features(dst, k, overhead)
    matches = cv.BFMatcher().knnMatch(da, db, k=2)
    idx = [(m.queryIdx, m.trainIdx) for m, n in matches if m.distance < .75 * n.distance]
    i, j = np.array(idx, int).reshape(-1, 2).T
    x, y = np.rint(a[i]).astype(int).T
    ok = (x >= 0) & (x < SIZE[0]) & (y >= 0) & (y < SIZE[1])
    z = depth[y[ok], x[ok]]
    use = np.isfinite(z)
    return unproject(a[i[ok]][use], z[use], k), b[j[ok]][use], len(idx)


def pose(pair, k):
    p, uv, n = pair
    report = dict(ratio_matches=n, source_depth=len(p), inliers=0, transform=None)
    if len(p) < 12:
        return report
    cv.setRNGSeed(42)
    good, rv, t, inliers = cv.solvePnPRansac(
        p, uv, k, None, iterationsCount=3000, reprojectionError=3,
        confidence=.999, flags=cv.SOLVEPNP_EPNP)
    if not good:
        return report
    ind = inliers.ravel()
    report['inliers'] = len(ind)
    if len(ind) < 12:
        return report
    rv, t = cv.solvePnPRefineLM(p[ind], uv[ind], k, None, rv, t)
    r, _ = cv.Rodrigues(rv)
    mat = np.eye(4)
    mat[:3, :3], mat[:3, 3] = r, t[:, 0]
    report.update(transform=mat.tolist(), distance_m=float(np.linalg.norm(t)),
                  center_in_source_m=(-r.T @ t[:, 0]).tolist())
    return report


def check_other_light(mat, pair, k):
    p, uv, _ = pair
    mat = np.array(mat)
    xyz = p @ mat[:3, :3].T + mat[:3, 3]
    proj = xyz @ k.T
    err = np.linalg.norm(proj[:, :2]/proj[:, 2:] - uv, axis=1)
    keep = (xyz[:, 2] > 0) & (err <= 3)
    return dict(candidates=len(p), within_3px=int(keep.sum()),
                median_all_px=float(np.median(err)) if len(err) else None)


def solve(run):
    locks = json.loads((RECORD / 'predictions.json').read_text(encoding='utf8'))['views']
    outputs = {}
    for target in 'BC':
        pairs = {}
        for sun in ('30', '270'):
            images = []
            for station in ('A', target):
                key = station + '_' + sun
                file = run / 'inputs' / (key + '.npz')
                if digest(file) != locks[key]['input_sha256']:
                    raise ValueError(key)
                with np.load(file, allow_pickle=False) as pair:
                    k = pair['K']
                    images.append(gray8(pair['left']))
            name = 'A_' + sun
            file = run / 'predictions' / (name + '.npz')
            if digest(file) != locks[name]['prediction_sha256']:
                raise ValueError(name)
            with np.load(file, allow_pickle=False) as pred:
                pairs[sun] = candidates(*images, pred['depth_m'], k, target == 'C')
        report = {sun: pose(pair, k) for sun, pair in pairs.items()}
        for sun, other in (('30', '270'), ('270', '30')):
            transform = report[sun]['transform']
            if transform is not None:
                report[sun]['other_light'] = check_other_light(transform, pairs[other], k)
        if all(v['transform'] is not None for v in report.values()):
            a, b = (np.asarray(v['transform']) for v in report.values())
            report['center_difference_m'] = float(np.linalg.norm(
                np.linalg.inv(a)[:3, 3] - np.linalg.inv(b)[:3, 3]))
            r = a[:3, :3] @ b[:3, :3].T
            report['rotation_difference_deg'] = float(np.rad2deg(
                np.arccos(np.clip((np.trace(r)-1) / 2, -1, 1))))
        p, uv, n = zip(*pairs.values())
        report['pooled'] = pose((np.concatenate(p), np.concatenate(uv), sum(n)), k)
        outputs[target] = report
        print(target, report, flush=True)
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = solve(args.run)
    with args.out.open('x', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
