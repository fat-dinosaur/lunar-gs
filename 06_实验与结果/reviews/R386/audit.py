"""Read a sealed run only. The deployment code takes no labels."""
import argparse
import json
import csv
from collections import Counter
from pathlib import Path
import time
import numpy as np
from checks import assign, naive
from common import (CAM, HERE, SCENES, alg, cache, field, frames, sha, load, save, source, peak)


def _table(path, rows):
    with path.open('x', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def _precheck(data, run, lockfile):
    assert sha(run/'predictions.json') == sha(lockfile)
    lock = load(lockfile)
    assert lock['source'] == source() and sorted(lock['fields']) == SCENES
    for k in SCENES:
        rec = lock['fields'][k]
        assert rec['input'] == sha(data/'inputs'/(k+'.npz'))
        assert rec['trace'] == sha(run/k/'trace.npz')
        assert set(alg.ARMS) == set(rec['outputs'])
        for name, fp in rec['outputs'].items():
            assert fp == sha(run/k/(name+'.npz'))


def _stages(targets, grids, log):
    anchor = near = winner = written = 0
    rows = {x['anchor']: x for x in log}
    for u, v, d in targets:
        hits = [i for i, (x, y, *_) in enumerate(grids) if np.hypot(u-x, v-y) <= 1]
        anchor += bool(hits)
        good = [i for i in hits if grids[i][2]-1 <= d <= grids[i][3]+1]
        near += bool(good)
        chosen = [i for i in good if abs(rows[i].get('d', np.inf)-d) <= 1]
        winner += bool(chosen)
        written += any(rows[i]['reason']=='birth' for i in chosen)
    return dict(anchors_covered=anchor, near_grid=near, proposed_hit=winner,
                written_nominal=written)


def _gain(a, b, photos):
    diff = (a-photos)**2-(b-photos)**2
    return np.stack([diff[:, p::2].sum((1, 2)) for p in (0, 1)], axis=1).ravel()


def _summary(rows):
    tab = {}
    for mode in alg.ARMS:
        group = [r for r in rows if r['arm']==mode]
        sums = {k: sum(r[k] for r in group) for k in (
            'nt', 'added', 'tp', 'fp', 'fn', 'dist_sum', 'near_grid', 'proposed_hit',
            'written_nominal', 'anchors_covered', 'overlap', 'conflict', 'gain')}
        tp, n, m = (sums[k] for k in ('tp', 'nt', 'added'))
        tab[mode] = dict(sums, scenes=len(group), multi=sum(r['tp']>=2 for r in group),
                         precision=tp/m if m else None, recall=tp/n if n else None,
                         f1=2*tp/(n+m) if n+m else None, mean_hit=sums['dist_sum']/tp if tp else None,
                         empty_fp=sum(r['fp'] for r in group if not r['nt']),
                         hurt=sum(r['gain'] < -1e-10 for r in group))
    return tab


def audit(data, run, dest, lockfile):
    _precheck(data, run, lockfile)
    dest.mkdir(parents=True, exist_ok=False)
    trials, decisions = [], []
    pixel = diff = tail = 0.
    min_marginal = np.inf
    margins = 0
    cost = Counter()
    counts = Counter()
    for k in SCENES:
        photo, old = frames(data/'inputs'/(k+'.npz'))
        with np.load(data/'truth'/(k+'.npz'), allow_pickle=False) as f:
            target, kind = f['targets'], str(f['kind'].item())
        ref = naive.render(CAM, old)
        with np.load(run/k/'trace.npz', allow_pickle=False) as pack:
            trace = json.loads(pack['raw'].tobytes())
        pixel = max(pixel, float(abs(ref-cache.render(CAM, old)).max()))
        for name in alg.ARMS:
            path = run/k/(name+'.npz')
            full = field.read(path)
            log = trace['arms'][name]
            geometry = assign.evaluate(CAM, old, full, target)
            assert assign.flow(CAM, old, full, target) == geometry['tp']
            pairs = {i: (j, e) for i, j, e in geometry.pop('pairs')}
            hits = sorted([l for l in log if l['reason']=='birth'], key=lambda l:l['order'])
            assert len(hits) == geometry['added']
            begin = time.perf_counter()
            updated = naive.render(CAM, full)
            cost['naive_seconds'] += time.perf_counter()-begin
            counts['naive'] += 1
            pixel = max(pixel, float(abs(updated-cache.render(CAM, full)).max()))
            gain = _gain(ref, updated, photo)
            if name in ('guard', 'disjoint'):
                tail = max(tail, float(abs(updated-naive.render(CAM, full, cut=np.inf)).max()))
                for i, hit in enumerate(hits):
                    reduced = {f: np.delete(a, i+len(old['xyz']), axis=0) for f, a in full.items()}
                    no = naive.render(CAM, reduced)
                    delta = _gain(no, updated, photo)
                    diff = max(diff, float(np.max(abs(delta-hit['final']['gain']))))
                    min_marginal = min(min_marginal, float(delta.min()))
                    assert np.all(delta > np.asarray(hit['final']['floor']))
                    margins += 1
            stages = _stages(target, trace['info']['grids'], log)
            trials.append(dict(case=k, kind=kind, arm=name, **geometry, **stages,
                               anchors=len(log), bank=trace['info']['proposed'],
                               overlap=sum(bool(l['overlap']) for l in hits),
                               conflict=sum(l['reason']=='conflict' for l in log),
                               gain=float(gain.sum()), weakest=float(gain.min())))
            for r in log:
                i = r.get('order')
                t, e = pairs.get(i, ('', ''))
                decisions.append(dict(case=k, arm=name, anchor=r['anchor'],
                                      u=r.get('u', ''), v=r.get('v', ''), d=r.get('d',''),
                                      reason=r['reason'], output=i, target=t, err=e,
                                      overlap=len(r.get('overlap', [])),
                                      gain=r.get('gain',''), far=r.get('far','')))
    assert pixel <= 1e-9 and diff <= 1e-7 and len(trials)==84
    _table(dest/'trials.csv', trials)
    _table(dest/'decisions.csv', decisions)
    report = dict(all=_summary(trials), controls=_summary([r for r in trials if int(r['case']) < 4]),
                  checks=dict(pixel_max=pixel, marginal_max=diff, tail_max=tail,
                              margins=margins, min_marginal=float(min_marginal) if margins else None))
    save(dest/'summary.json', report)
    save(dest/'runtime.json', dict(cost, frames=counts['naive'], peak=peak()))
    print(report['checks'])
    for name, row in report['all'].items():
        print(name, *(row[i] for i in ('nt', 'added', 'tp', 'fp', 'fn', 'overlap', 'f1')))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('data', 'run', 'dest'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    audit(args.data, args.run, args.dest, HERE/'archive'/'predictions.json')
