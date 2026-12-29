"""仅核验 E058 回执全幅 mix_count。只记总数，不输出带外估计，不打分。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections import Counter
from tempfile import TemporaryFile
import numpy as np

from inputs import (H, W, TMP, RAW, HERE, PAIRS, view, other, project_from, stereo, load,
                    need, save)
from lock import gate
from forward import stable, raster


def mix(pair):
    img, partner, disp = view(other(pair))
    t = project_from(other(pair))
    u0, v0 = stable(disp)
    best = np.zeros(W*H)
    ctr = Counter()
    index = np.arange(H, dtype='i4')
    sample = np.dtype([('dst', '<i4'), ('d', '<f8')])
    count = 0
    with TemporaryFile(dir=TMP) as temp:
        for low in range(0, len(u0), 6144):
            x, y = u0[low:low+6144], v0[low:low+6144]
            d = disp[y, x].astype(float)
            take = stereo(img, partner, x, y, d) >= .8
            x, y, d = x[take], y[take], d[take]
            a = np.zeros(len(x))
            b = np.zeros(len(x))
            for i in (-1, 0, 1):
                a += disp[y+i, x+1] - disp[y+i, x-1]
                b += disp[y+1, x+i] - disp[y-1, x+i]
            a, b = a/12., b/12.
            center = t @ np.array([x, y, np.ones(len(x)), d])
            ax = t[:, 0:1]+t[:, 3:4]*a
            ay = t[:, 1:2]+t[:, 3:4]*b
            e = raster(center, ax, ay, d, a, b, y*W+x, ctr, rowmap=index)
            if e is None:
                continue
            dst, z = e[1], e[3]
            np.maximum.at(best, dst, z)
            r = np.empty(len(dst), dtype=sample)
            r['dst'], r['d'] = dst, z
            r.tofile(temp)
        temp.seek(0)
        while len(part := np.fromfile(temp, dtype=sample, count=65536)):
            count += int((part['d'] >= best[part['dst']]-1).sum())
    return count


if __name__ == '__main__':
    blocks = gate()
    report = {}
    stats = load(HERE/'frozen.json')['input_counts']
    for p in PAIRS:
        r = stats[p]
        got = dict(mix_count=mix(p), smooth=r['W']['stable'], selected=r['N']['accepted'],
                   weak_back=r['W']['behind'], weak_stretch=r['W']['wide'],
                   zero_back=r['Z']['behind'], zero_stretch=r['Z']['wide'])
        with np.load(RAW/f'{p}.npz') as f:
            band = int(f['nearN'].sum())
        report[p] = dict(computed=got, original=blocks[p]['stats'], band_mix_count=band)
        print(p, got, got == blocks[p]['stats'], flush=True)
    save(TMP/'mass.json', report)
    need(all(r['computed'] == r['original'] for r in report.values()), 'mass')
