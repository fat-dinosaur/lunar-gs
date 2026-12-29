"""看过主表后追加的解释。检查固定预算可达性与已拟合模型的切线项，不做新拟合。"""
import csv
from pathlib import Path
import sys
import numpy as np
from score import HERE, PAIRS, read, sha, load_samples, masks, mean


def detail(a, area, key):
    fb, t, d = a['fb'][0], a['t'], a['d']
    v = a[area] & np.isfinite(d) & np.isfinite(t)
    bad = abs(fb/d-t) > 1.
    fine = v & ~bad & (abs(d-fb/t) <= 1.)
    pair = fine.all(1)
    lo, hi = fb/(d+.8), fb/(d-.8)
    out = (lo < t-1.) | (hi > t+1.)
    inside = (lo <= t+1.) & (hi >= t-1.)
    count = lambda b: int(b[:, 0].sum())
    row = dict(area=area, pair=key, n=count(v), bad=count(v & bad),
               could_fix=count(v & bad & inside), could_enter=count(v & ~bad & out),
               could_enter_fine=count(fine & out), n_pair=pair.sum())
    gap = t[:, 1]-t[:, 0]
    def same(m, d4):
        return 1000*abs(fb/d4-fb/a[m][:, 0]-gap)
    p, q = same('P', a['P4']), same('Q', a['Q4'])
    tangent = a['Q'][:, 0]+.8*a['Qcoef'][:, 0, 1]
    linear_part = same('Q', tangent)
    row.update(p_same=mean(p[pair]), tangent_same=mean(linear_part[pair]), q_same=mean(q[pair]),
               tangent_out=int(((abs(tangent-d[:, 0]) > .80000001) & pair).sum()))
    free = ~(a['Pbound'] | a['Qbound']).any(1)
    for name, mask in [('interior', free), ('cheaper', a['Qloss'][:, 0] < a['Ploss'][:, 0])]:
        use = pair & mask
        row[name] = int(use.sum())
        for m in ('P', 'Q'):
            z = fb/a[m]
            row[name+'_'+m+'_ind'] = mean(1000*abs(z[:, 1]-z[:, 0]-gap)[use])
    return row


def main(polar, run, file):
    lock = read(HERE/'seal.json')
    assert lock == read(run/'seal.json')
    assert all(sha(run/(k+'.npz')) == lock['files'][k+'.npz'] for k in PAIRS)
    parts = {k: load_samples(polar, run, k, masks(k[0])['lower']) for k in PAIRS}
    parts['pool'] = {n: np.concatenate([a[n] for a in parts.values()]) for n in parts['A_30']}
    rows = [detail(a, area, key) for area in ('terrain', 'full') for key, a in parts.items()]
    with file.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.10g') if isinstance(v, float) else v
                             for k, v in row.items()})


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('checks required')
    main(*map(Path, sys.argv[1:]))
