"""事后检查 W 独有及覆盖重叠。用按整数平面法择出的 W 胜出源格，分别定位拒绝理由。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from inputs import (DU, DV, W, H, TMP, PAIRS, RAW, FB, need, other, view, stereo,
                    coordinate, save)
from reference import verify, reference, AT
from fill import report, cast, add


def classify(pair, indices):
    l, r, d = view(other(pair))
    y, x = np.divmod(indices, W)
    disp = d[y, x].astype(float)
    corr = stereo(l, r, x, y, disp)
    xc = x-disp
    ok = (x >= 3) & (x < W-3) & (y >= 3) & (y < H-3) & (xc >= 3) & (xc < W-4)
    i = np.flatnonzero(ok)
    j = np.floor(xc[i]).astype(int)
    frac = (xc[i]-j)[:, None]
    v = y[i, None]+DV
    a = l[v, x[i, None]+DU].astype(float)
    b = (1-frac)*r[v, j[:, None]+DU]+frac*r[v, j[:, None]+DU+1]
    reasons = np.full(len(indices), 'support', dtype='U9')
    valid = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    low0, low1 = a.std(1) < .005, b.std(1) < .005
    reasons[i] = np.select([~valid, low0 & low1, low0, low1, corr[i] < .8],
                           ['support', 'both_low', 'left_low', 'right_low', 'corr_low'], 'pass')
    need(np.array_equal(reasons == 'pass', corr >= .8), 'gate')
    return reasons


def main():
    verify()
    table, overlap, examples = {}, {}, {}
    for pair in PAIRS:
        q, gt, dr, old, _, regions = reference(pair)
        with np.load(RAW/f'{pair}.npz') as f:
            n, w = f['N'], f['W']
        # 所有已供给且可评分的缺口。只解释 W 胜者，不重新选取。
        idx = np.flatnonzero(~np.isfinite(old) & q & np.isfinite(w))
        with np.load(TMP/f'ray/{pair}.npz') as f:
            win = f['winnerW'].ravel()[idx]
            ties = f['tiesW'].ravel()[idx] > 1
        why = classify(pair, win)
        shared = np.isfinite(n[idx])
        bigger = (w[idx]-n[idx]) > 1e-8
        need(not np.any((~shared | bigger) & (why == 'pass')), 'unexpected N skip')
        ew, en = (abs(FB/a[idx]-gt[idx]) for a in (w, n))
        for zone, loc in regions.items():
            m = loc[idx]
            if zone == 'not_other':
                continue
            joint = m & shared
            row = dict(W=cast(m), N=cast(joint), shared_different=cast(joint & bigger),
                       hit_W_on_shared=cast(joint & (ew < .05)), hit_N=cast(joint & (en < .05)),
                       hit_lost_W=cast(joint & (ew >= .05) & (en < .05)),
                       hit_gained_W=cast(joint & (ew < .05) & (en >= .05)),
                       shared_sum_W_m=float(ew[joint].sum()), shared_sum_N_m=float(en[joint].sum()))
            for code in (pair, 'sum'):
                add(overlap, (code, zone), row)
            for reason in ('support', 'both_low', 'left_low', 'right_low', 'corr_low'):
                use = m & ~shared & (why == reason)
                values = dict(n=cast(use), hit50=cast(use & (ew < .05)),
                              gross=cast(use & (ew > 1)), onepx=cast(use & (abs(w[idx]-dr[idx]) <= 1)),
                              tied=cast(use & ties), sum_m=float(ew[use].sum()))
                for code in (pair, 'sum'):
                    add(table, (code, zone, reason), values)
        for tag, test in [('ground_hit', regions['lower'][idx] & (ew < .05)),
                          ('ground_miss', regions['lower'][idx] & (ew >= .05)),
                          ('gross', ew > 1)]:
            ids = np.flatnonzero(test & ~shared)
            if len(ids):
                k = ids[0]
                x, y = coordinate(idx[k])
                examples[pair+'/'+tag] = dict(x=int(x), y=int(y), donor_x=int(win[k] % W),
                                              donor_y=int(win[k] // W), reason=str(why[k]))
    report(table, 'excluded', ('pair','zone','reason'))
    report(overlap, 'overlap', ('pair','zone'))
    save(AT/'examples.json', examples)
    print(overlap['sum','lower'])
    print({z: v for (p, k, z), v in table.items() if p == 'sum' and k == 'lower'})


if __name__ == '__main__':
    main()
