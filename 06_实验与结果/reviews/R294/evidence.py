"""在完整接收带上给原值及提案计算图像证据。无旧值时不计算旧值相关。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.ndimage import map_coordinates
from inputs import (RAW, FACT, TMP, PAIRS, K, ROWS, MODES, FB, DU, DV, gate42,
                    coordinate, project_from, other, view, stereo, zncc, digest, load, save)


def sample(img, x, y):
    return map_coordinates(img, (y, x), order=1, prefilter=False, mode='constant',
                           cval=np.nan, output=np.float64)


def cross(a, b, mat, x, y, d, shifted):
    """从接收站 S 正视的切平面投回 O。只用两幅左眼图的 49 点有效支撑。"""
    step = K[0, 0]*.004*d[:, None]/FB
    u, v = x[:, None]+DU*step, y[:, None]+DV*step
    src = sample(a, u, v)
    l, m, w = [r[0]*u+r[1]*v+r[2]+r[3]*d[:, None] for r in mat]
    w[w <= 0] = np.nan
    l, m = l/w, m/w
    result = [zncc(src, sample(b, l, m))]
    if shifted:
        result.append(zncc(src, sample(b, l, m+24)))
    return result


def compute(pair):
    left, right, disp = view(pair)
    partner = view(other(pair))[0]
    mat = project_from(pair)
    old = disp[ROWS].ravel().astype(float)
    data = {'S': old}
    with np.load(RAW/f'{pair}.npz') as f:
        for mode in 'S'+MODES:
            d = old if mode == 'S' else f[mode]
            finite = np.flatnonzero(np.isfinite(d))
            corr = np.full(len(old), np.nan)
            x, y = coordinate(finite)
            corr[finite] = stereo(left, right, x, y, d[finite])
            data['C'+mode] = corr
            if mode == 'S':
                continue
            target = [np.full(len(old), np.nan) for _ in range(2 if mode == 'N' else 1)]
            for start in range(0, len(finite), 4096):
                cut = slice(start, start+4096)
                ids = finite[cut]
                res = cross(left, partner, mat, x[cut], y[cut], d[ids], mode == 'N')
                for vals, out in zip(res, target):
                    out[ids] = vals
            data['D'+mode] = target[0]
            if mode == 'N':
                data['XN'] = target[1]
    np.savez(FACT/f'{pair}.npz', **data)
    result = {'S': int(np.isfinite(old).sum())}
    with np.load(RAW/f'{pair}.npz') as f:
        for m in MODES:
            result[m+'_missing'] = int((~np.isfinite(old) & np.isfinite(f[m])).sum())
        result['B_missing'] = int((~np.isfinite(old) & (data['CN'] >= .8)).sum())
        result['K_missing'] = int((~np.isfinite(old) & (data['DN'] >= .6)).sum())
        result['BK_missing'] = int((~np.isfinite(old) & (data['CN'] >= .8) & (data['DN'] >= .6)).sum())
    return result


def main():
    gate42()
    FACT.mkdir(exist_ok=True, parents=True)
    details = {}
    for pair in PAIRS:
        details[pair] = compute(pair)
        print(pair, details[pair], flush=True)
    hashes = {f'{folder.name}/{pair}.npz': digest(folder/f'{pair}.npz')
              for folder in (RAW, FACT) for pair in PAIRS}
    save(TMP/'initial.json', dict(hashes=hashes, support=details, input_counts=load(TMP/'sources.json')))


if __name__ == '__main__':
    main()
