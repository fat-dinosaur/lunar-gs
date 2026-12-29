"""按站灯逐带验旧支撑存档，独立三维分支另核全部有无 S 位置。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections import Counter
import numpy as np

from inputs import (TMP, RAW, FACT, LAB, HERE, PAIRS, MODES, W, START, need,
                    coordinate, load, save)
from lock import RUN, gate, check_missing, ORDER
from votes import moves


def measure(box, name, own, ref):
    it = box.setdefault(name, dict(total=0, common=0, domain=0, maximum=0., above_1e_8=0))
    a, b = np.isfinite(own), np.isfinite(ref)
    keep = a & b
    delta = abs(own[keep]-ref[keep])
    it['total'] += len(a)
    it['common'] += int(keep.sum())
    it['domain'] += int((a != b).sum())
    it['maximum'] = max(it['maximum'], float(delta.max(initial=0)))
    it['above_1e_8'] += int((delta > 1e-8).sum())


def compare_rays(pair, raw, old):
    out = {}
    with np.load(TMP/f'ray/{pair}.npz') as check:
        for m in 'NPW':
            d, z = raw[m], check[m].ravel()
            own, their = raw['winner'+m], check['winner'+m].ravel()
            n, v = raw['count'+m], check['count'+m].ravel()
            tied = check['ties'+m].ravel() > 1
            need(np.array_equal(n, v), pair+' hit count '+m)
            need(np.array_equal(n > 0, np.isfinite(z)), 'ray support')
            take = n > 0
            delta = abs(d-z)
            diff = own != their
            missing = ~np.isfinite(old)
            item = dict(cells=int(take.sum()), events=int(n.sum()), count_diff=int((n != v).sum()),
                        max_abs_px=float(delta[take].max()), over_1e_8=int((delta > 1e-8).sum()),
                        missing_cells=int((take & missing).sum()),
                        missing_max_abs_px=float(delta[take & missing].max(initial=0.)),
                        tied_ray=int(tied.sum()), different_id=int(diff.sum()),
                        different_non_tie=int((diff & ~tied).sum()),
                        max_if_different=float(delta[diff].max(initial=0.)))
            if diff.any():
                j = np.flatnonzero(diff)[0]
                x, y = coordinate(j)
                item['example'] = dict(x=int(x), y=int(y), first_src=int(own[j]),
                                       ray_src=int(their[j]), disparity_diff_px=float(delta[j]),
                                       tied_ray=bool(tied[j]), missing=bool(missing[j]))
            out[m] = item
    return out


def receipts(pair, raw, facts, stats, switches, exact):
    old = facts['S']
    for j, top in enumerate(START):
        tag = f'{pair}_{top}'
        with np.load(RUN/f'{tag}.npz') as z:
            ids, columns, zstate, signal = [z[c] for c in ('ids','d','state','measure')]
        with np.load(LAB/f'e57/run/{tag}.npz') as prev:
            need(np.array_equal(prev['ids'], ids) and np.array_equal(prev['state'][:, :2], zstate)
                 and np.array_equal(prev['d'][:, :2], columns[:, :2]), 'E057 carry')
        at = ids+(64*j-16)*W
        ok = np.flatnonzero(np.isfinite(old[j*64*W:(j+1)*64*W]))+j*64*W
        need(np.array_equal(at, ok) and np.array_equal(columns[:, 0], old[at]), 'source address')
        c0, c0ref = facts['CS'][at], signal[:, 0, 0]
        measure(stats, 'C0', c0, c0ref)
        flag = zstate[:, 0] == 8
        for i, m in enumerate(ORDER, 2):
            d = raw[m][at]
            ref = np.where(columns[:, i] > 0, columns[:, i], np.nan)
            need(np.all((columns[:, i] > 0) | (columns[:, i] == -1)), 'missing sentinel')
            measure(stats, m, d, ref)
            c, v = facts['C'+m][at], facts['D'+m][at]
            measure(stats, 'C1_'+m, c, signal[:, i, 0])
            measure(stats, 'D1_'+m, v, signal[:, i, 1])
            if m == 'N':
                measure(stats, 'X1_N', facts['XN'][at], signal[:, i, 2])
            ballot = moves(old[at], d, c0, c, v, flag, facts['XN'][at] if m == 'N' else None)
            jump = abs(ref-old[at]) > 2
            a, b, x = signal[:, i].T
            local = jump & (a > c0ref+.05)
            passed = local & (a >= .8) & (b >= .6)
            closer = ref > old[at]
            labels = dict(M=jump, H=passed & (closer | (flag & (a > c0ref+.15))),
                          E=local, B=jump & (a >= .8), J=local & (a >= .8),
                          K=jump & (b >= .6), D=passed, Y=passed & closer,
                          X=local & (a >= .8) & (x >= .6))
            for k, value in ballot.items():
                switches[m+'_'+k] += int((value != labels[k]).sum())
            exact['gain15'] += int((passed & ~closer & flag & ((a-c0ref) == .15)).sum())
            exact['jump2'] += int((abs(ref-old[at]) == 2).sum())
            exact['gain05'] += int((jump & ((a-c0ref) == .05)).sum())


def main():
    table = check_missing(gate())
    report = dict(missing=table, fields={}, ray={}, thresholds=Counter(), switches=Counter())
    for p in PAIRS:
        with np.load(RAW/f'{p}.npz') as file, np.load(FACT/f'{p}.npz') as facts:
            raw = dict(file)
            report['ray'][p] = comparison = compare_rays(p, raw, facts['S'])
            receipts(p, raw, dict(facts), report['fields'], report['switches'], report['thresholds'])
            print(p, [(k, r['max_abs_px'], r['different_id'], r['different_non_tie'])
                      for k, r in comparison.items()], flush=True)
            del raw
    report['mass'] = load(TMP/'mass.json')
    save(TMP/'compare.json', report)
    print('thresholds', report['thresholds'], 'votes', +report['switches'])
    print('max', max(item['maximum'] for item in report['fields'].values()),
          'different', {k: v for k, v in report['fields'].items() if v['domain'] or v['above_1e_8']})


if __name__ == '__main__':
    main()
