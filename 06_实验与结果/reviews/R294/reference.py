"""只在独立预测和原预测验锁后使用。参考为历史配准扫描的 Q，不调整既有预测。"""
from hashlib import sha256
import csv
import numpy as np

from inputs import (LAB, REC, TMP, POL, W, SIZE, START, ROWS, FB, FACT, load, check, need)
from lock import gate, check_missing

Q_HASH = {
    'A': 'eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861',
    'B': 'bcfeedce990d322eee9457331d257e4c8ff6f77c7c8ca33ac734c99f7b27bb54'}
OLD_HASH = 'ec6bb243e41a6ee0e411427fba47f306f3708c1891e9b525d8d9db2936edd71e'
AT = TMP/'out'
ROI = np.tile((np.arange(W) >= 400) & (np.arange(W) < 1904), len(ROWS))
SPLIT = ('lower', 'band', 'other', 'unresolved')


def verify():
    check_missing(gate())
    check(REC/'E049/predictions.json', OLD_HASH)
    AT.mkdir(exist_ok=True)


def output(name, rows):
    with (AT/name).open('w', encoding='utf-8', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def masks(pair, has):
    station = pair[0]
    path = TMP/'zones'
    den = load(path/'denominators.json')[station]
    with np.load(path/f'{station}.npz') as z:
        for key in ('r1', 'r2'):
            need(sha256(z[key].tobytes()).hexdigest() == den['mask_sha256'][key], 'polygon')
        a, b = (z[key][ROWS].ravel() for key in ('r1', 'r2'))
    lo, hi = (a == 1) & (b == 1), ((a == 1) | (a == 2) | (b == 1) | (b == 2))
    non = (a == 3) & (b == 3)
    result = dict(full=np.ones(SIZE, bool), lower=lo, band=hi & ~lo, other=non,
                  unresolved=~hi & ~non, upper=hi, not_other=~non)
    need((sum(result[key].astype('i1') for key in SPLIT) == 1).all(), 'partition')
    for name, ok in [('full', result['full']), ('roi', ROI)]:
        counts = [[int((ok & result[key] & s).sum()) for s in (~has, has)] for key in SPLIT]
        need(den[pair][name]['missing_available_by_zone'] == counts, 'zone counts')
    return result


def reference(pair):
    path = POL/f'eval/{pair[0]}.npz'
    check(path, Q_HASH[pair[0]])
    with np.load(path) as z:
        q, gt, dr = [z[key][ROWS].ravel() for key in ('q', 'depth_m', 'disparity_px')]
    need(q.dtype == bool and not np.any(q & ~ROI), 'ROI')
    need(np.all(gt[q] > 0) and np.all(abs(gt[q]*dr[q]-FB) < 1e-10), 'Q calibration')
    with np.load(FACT/f'{pair}.npz') as z:
        origin = z['S']
    with np.load(POL/f'run/predictions/{pair}.npz') as z:
        need(np.array_equal(origin, z['disparity_px'][ROWS].ravel(), equal_nan=True), 'S identity')
        historical = z['depth_m'][ROWS].ravel()
    return q, gt, dr, origin, historical, masks(pair, np.isfinite(origin))


def initial(pair, old):
    blocks = load(REC/'E049/predictions.json')['blocks']
    vals = []
    for y in START:
        key = f'{pair}_sgbm_{y}'
        f = LAB/f'e49/run/{key}/init.npz'
        check(f, blocks[key]['files']['init.npz'])
        with np.load(f) as q:
            mask = q['mask']
            z, d = np.full((2, 96, W), np.nan)
            z[mask], d[mask] = q['raw'], q['start']
            vals.append(np.stack([z[16:80], d[16:80]]))
    a, b = np.concatenate(vals, axis=1).reshape(2, -1)
    need(np.array_equal(old, b, equal_nan=True), 'E049 addresses')
    return a
