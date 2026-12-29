"""R294 only. Reconstruct two image partitions and count raw S coverage, without Q."""
import argparse
from fractions import Fraction
from hashlib import file_digest, sha256
import json
from math import ceil
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[3]
H, W = 1216, 1936
LABELS = 'UTPX'
ROWS = (96 + 192 * np.arange(6)[:, None] + np.arange(64)).ravel()
FULL, ROI = slice(None), slice(400, 1904)


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def raster(parts, half=1):
    """Horizontal scanline pairs, exact endpoints. half=0 reproduces a wrong convention."""
    arr = np.zeros((H, W), dtype=np.uint8)
    for label, vertices in parts:
        require(label in tuple(LABELS) and len(vertices) >= 3, 'bad polygon')
        require(all(type(x) is type(y) is int and 0 <= x <= W and 0 <= y <= H
                    for x, y in vertices), 'vertex outside grid or not integral')
        cuts = [[] for _ in range(H)]
        for (a, b), (c, d) in zip(vertices, vertices[1:] + vertices[:1]):
            if b > d:
                a, b, c, d = c, d, a, b
            for y in range(b, d):
                x_edge = a + Fraction((c-a)*(2*(y-b)+half), 2*(d-b))
                cuts[y].append(ceil(x_edge - Fraction(half, 2)))
        for y, row in enumerate(cuts):
            require(len(row) % 2 == 0, 'odd number of cuts')
            row.sort()
            for l, r in zip(row[::2], row[1::2]):
                arr[y, l:r] = LABELS.index(label)
    return arr


def raycheck(parts):
    """Independent column passes; count directed upward ray crossings after x perturbation."""
    arr = np.zeros((H, W), dtype=np.uint8)
    y2 = 2*np.arange(H, dtype=np.int64) + 1
    for label, vertices in parts:
        inside = np.zeros((H, W), dtype=bool)
        for (a, b), (c, d) in zip(vertices[-1:] + vertices[:-1], vertices):
            if a > c:
                a, b, c, d = c, d, a, b
            for x in range(a, c):
                # At a tie y(edge)=y(center), evaluate at x(center)+epsilon.
                diff = (y2-2*b)*(c-a) - (d-b)*(2*(x-a)+1)
                inside[:, x] ^= diff >= 0 if d < b else diff > 0
        arr[inside] = LABELS.index(label)
    return arr


def zones(r1, r2):
    # TT, any T/P except TT, XX, residual
    tp = np.isin(r1, [1, 2]) | np.isin(r2, [1, 2])
    return np.select([(r1 == 1) & (r2 == 1), tp, (r1 == 3) & (r2 == 3)],
                     np.arange(3, dtype=np.uint8), default=3)


def digest(path):
    with path.open('rb') as src:
        return file_digest(src, 'sha256').hexdigest()


def read_s(run, view, entry):
    src = run/'inputs'/f'{view}.npz'
    dst = run/'predictions'/f'{view}.npz'
    require(digest(src) == entry['input_sha256'], view+' input')
    require(digest(dst) == entry['prediction_sha256'], view+' prediction')
    with np.load(src, allow_pickle=False) as inp:
        roi = inp['roi'].astype(bool)
        expected = np.zeros((H, W), dtype=bool)
        expected[32:1184, ROI] = True
        require(np.array_equal(roi, expected) and roi.sum() == entry['roi'], 'ROI')
    with np.load(dst, allow_pickle=False) as pred:
        d, z = pred['disparity_px'], pred['depth_m']
        s = np.isfinite(d)
        require(s.shape == (H, W) and np.array_equal(s, np.isfinite(z)), view+' support')
        require(np.isnan(d[~s]).all() and np.isnan(z[~s]).all(), view+' missing sentinel')
        require((d[s] >= 64).all() and (d[s] <= 367).all() and (z[s] > 0).all(), view+' range')
        require((s & roi).sum() == entry['predicted_roi'], view+' published count')
    return s[ROWS]


def run_audit(run, out):
    require(np.array_equal(ROWS, np.flatnonzero((np.arange(H)-96) % 192 < 64)), 'bands')
    fixture = [['X', [[0, 0], [3, 0], [3, 3], [0, 3]]],
               ['T', [[0, 0], [3, 3], [0, 3]]], ['P', [[0, 0], [3, 0], [3, 3]]]]
    # The rising diagonal is the P triangle's left edge in image coordinates.
    require(np.array_equal(raster(fixture)[:3, :3], [[2, 2, 2], [1, 2, 2], [1, 1, 2]]),
            'half-open diagonal')
    views = json.loads((EXP/'records/E042/predictions.json').read_text('utf-8'))['views']
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for station in 'AB':
        masks, shifted = {}, {}
        for i in (1, 2):
            data = EXP/f'reviews/R278/reader{i}.json'
            parts = json.loads(data.read_text('utf-8'))[station]
            grid = raster(parts)
            require(np.array_equal(grid, raycheck(parts)), 'ray disagreement')
            masks[f'r{i}'] = grid
            shifted[f'r{i}'] = raster(parts, 0)[ROWS]
        np.savez_compressed(out/f'{station}.npz', **masks)
        with np.load(out/f'{station}.npz', allow_pickle=False) as saved:
            require(all(saved[k].dtype == np.uint8 and np.array_equal(saved[k], v)
                        for k, v in masks.items()), 'mask round trip')
        band = {k: v[ROWS] for k, v in masks.items()}
        zone = zones(**band)
        wrong = zones(**shifted)
        diff = (band['r1'] != shifted['r1']) | (band['r2'] != shifted['r2'])
        info = {'mask_sha256': {k: sha256(v.tobytes()).hexdigest() for k, v in masks.items()}}
        for lamp in (30, 270):
            key = f'{station}_{lamp}'
            s = read_s(run, key, views[key])
            counts = {}
            for name, sl in [('full', FULL), ('roi', ROI)]:
                old = s[:, sl]
                z = zone[:, sl]
                cross = np.bincount((z*2+old).ravel(), minlength=8).reshape(4, 2)
                require(cross[:, 1].sum() == old.sum() and
                        cross.sum() == 384*(W if name == 'full' else 1504), 'denominator')
                changed = z != wrong[:, sl]
                counts[name] = dict(missing=int((~old).sum()), available=int(old.sum()),
                                    missing_available_by_zone=cross.tolist(),
                                    corner_reader_change=int(diff[:, sl].sum()),
                                    corner_zone_change=int(changed.sum()),
                                    corner_zone_change_missing=int((changed & ~old).sum()))
            info[key] = counts
        report[station] = info
    (out/'denominators.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='existing E042 run directory')
    parser.add_argument('--out', type=Path, required=True, help='ignored mask cache')
    args = parser.parse_args()
    run_audit(args.run, args.out)
