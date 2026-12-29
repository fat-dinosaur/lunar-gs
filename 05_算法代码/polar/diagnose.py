"""Post-hoc scan checks of locked photographic poses and SGBM outliers."""
import argparse
import json
from pathlib import Path

import numpy as np

from fetch import digest
from geometry import VIEWS
from poses import RECORD, unproject
from score import H, W, inside, nearest, read

# First camera centre listed for each station, documentation v1.4, p. 17.
SURVEY = {'A': (-.303, -3.541, 1.346), 'B': (-.303, -5.500, 1.345),
          'C': (-3.540, -.316, 1.346)}


def cross_residual(source, target, transform, k):
    y, x = np.where(source['q'])
    xyz = unproject(np.column_stack((x, y)), source['depth_m'][y, x], k)
    other = xyz @ transform[:3, :3].T + transform[:3, 3]
    camera = other @ k.T
    u, v = (camera[:, :2] / camera[:, 2:]).T
    z = other[:, 2]
    ok = inside(u, v, z)
    a, b = nearest(v[ok]), nearest(u[ok])
    valid = target['q'][a, b]
    delta = np.full(len(x), np.nan)
    delta[np.flatnonzero(ok)[valid]] = z[ok][valid] - target['depth_m'][a[valid], b[valid]]
    return delta


def report(res):
    absolute = np.abs(res[np.isfinite(res)])
    if not len(absolute):
        return dict(n=0)
    return dict(n=len(absolute), median_abs_mm=float(np.median(absolute)*1000),
                p95_abs_mm=float(np.percentile(absolute, 95)*1000),
                above_100mm=float(np.mean(absolute > .10)))


def cross_check(scans, poses, k, station):
    t = poses[station]['pooled']['transform']
    if t is None:
        return {'failure': 'No pooled transformation'}
    mat = np.array(t)
    approx = mat.copy()
    nominal = np.linalg.norm(np.subtract(SURVEY[station], SURVEY['A']))
    approx[:3, 3] *= nominal / np.linalg.norm(mat[:3, 3])
    result = dict(nominal_m=float(nominal), estimated_m=float(np.linalg.norm(mat[:3, 3])))
    for src, dst in [('A', station), (station, 'A')]:
        m1, m2 = (mat, approx) if src == 'A' else (np.linalg.inv(mat), np.linalg.inv(approx))
        e1, e2 = (cross_residual(scans[src], scans[dst], m, k) for m in (m1, m2))
        both = np.isfinite(e1) & np.isfinite(e2)
        result[src + '_to_' + dst] = dict(
            source=len(e1), estimated=report(e1), nominal_scale=report(e2),
            paired_estimated=report(e1[both]), paired_nominal_scale=report(e2[both]))
    return result


def tails(scan, pred):
    mask = scan['q'] & np.isfinite(pred['depth_m'])
    d, r = pred['disparity_px'][mask], scan['disparity_px'][mask]
    abs_m = abs(pred['depth_m'][mask] - scan['depth_m'][mask])
    outside = (r < 64) | (r >= 368)
    edge = (d < 65) | (d >= 367)
    gross = abs_m > 1

    def describe(subset):
        return dict(n=int(subset.sum()), greater_1m=int((gross & subset).sum()),
                    fraction_total_abs_error=float(abs_m[subset].sum()/abs_m.sum()))

    return dict(all=describe(np.ones_like(gross)), ref_outside=describe(outside),
                ref_inside=describe(~outside), predicted_edge=describe(edge),
                gross=describe(gross), gross_and_predicted_edge=describe(edge & gross))


def main(run, evaluation):
    def record(name):
        return json.loads((RECORD / (name + '.json')).read_text(encoding='utf8'))

    lock, poses, scores = record('predictions'), record('poses'), record('scores')
    scans = {}
    outliers = {}
    for station in 'ABC':
        ref = evaluation / (station + '.npz')
        if digest(ref) != scores[station]['reference_sha256']:
            raise ValueError(station)
        scans[station] = read(ref)
    for key in VIEWS:
        path = run / 'predictions' / (key + '.npz')
        if digest(path) != lock['views'][key]['prediction_sha256']:
            raise ValueError(key)
        outliers[key] = tails(scans[key[0]], read(path))
    cross = {s: cross_check(scans, poses, np.asarray(lock['K']), s) for s in 'BC'}
    return dict(cross=cross, tails=outliers)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'evaluation', 'out'):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    data = main(args.run, args.evaluation)
    with args.out.open('x', encoding='utf8', newline='\n') as file:
        file.write(json.dumps(data, indent=2, allow_nan=False) + '\n')
