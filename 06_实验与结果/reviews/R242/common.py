"""R242 common geometry and signature checks. No scanning or rendering here."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEREO = ROOT / '05_算法代码/stereo_gs'
sys.path.insert(0, str(STEREO))
from lock49 import INIT, KEYS, REC, TOPS, load, need, save, sha

E49 = REC / 'E049'
LOCK = load(E49 / 'predictions.json')
PHOTO = load(REC / 'E044/predictions.json')['views']
ARMS = ('zero', 'M')


def verify():
    source = load(E49 / 'manifest.json')
    for path, expected in source['inputs'].items():
        need(sha(ROOT / path) == expected, path)
    for name in ('trials.csv', 'coverage.csv'):
        need(sha(E49 / name) == source['outputs'][name], name)
    return {name: sha(HERE / name) for name in ('PLAN.md', 'common.py', 'predict.py')}


def opened(path, expected):
    need(sha(path) == expected, path.name + ' changed')
    return np.load(path, allow_pickle=False)


def frozen(base, tag, name):
    key = name + '.npz'
    return opened(base / tag / key, LOCK['blocks'][tag]['files'][key])


def interior(mask):
    use = mask.copy()
    use[:16] = False
    use[80:] = False
    return use


def fit(mask, d):
    """Weighted affine fits. Columns are x, rows are y. d has one value per kernel."""
    h, w = mask.shape
    padded = np.full((h + 2, w + 2), np.nan)
    padded[1:-1, 1:-1][mask] = d
    # Normal equations in offsets with the center disparity subtracted.
    sw, sx, sy, sd, xx, xy, yy, xd, yd = np.zeros((9, len(d)))
    for v in (-1, 0, 1):
        for u in (-1, 0, 1):
            delta = padded[1+v:h+1+v, 1+u:w+1+u][mask] - d
            ok = np.isfinite(delta)
            delta[~ok] = 0
            wt = ok / (1 + delta**2)
            sw += wt
            sx += u*wt
            sy += v*wt
            sd += wt*delta
            xx += u*u*wt
            xy += u*v*wt
            yy += v*v*wt
            xd += u*wt*delta
            yd += v*wt*delta

    def slope(a, b, c, r, s):
        det = a*c - b*b
        valid = np.isfinite(det) & (det > 1e-10 * (a + c)**2)
        den = np.where(valid, det, 1.)
        gx, gy = (c*r-b*s) / den, (a*s-b*r) / den
        valid &= np.isfinite(gx) & np.isfinite(gy)
        return np.where(valid, gx, 0.), np.where(valid, gy, 0.), ~valid

    gx, gy, flat = slope(xx, xy, yy, xd, yd)
    # Eliminate the free intercept, solve for slopes, then restore the intercept.
    ax, ay, bad = slope(xx-sx*sx/sw, xy-sx*sy/sw, yy-sy*sy/sw,
                        xd-sx*sd/sw, yd-sy*sd/sw)
    pred = d + (sd - ax*sx - ay*sy)/sw
    invalid = (~bad) & (~np.isfinite(pred) | (pred <= 0))
    pred[bad | invalid] = d[bad | invalid]
    return gx, gy, flat, pred, bad, invalid
