"""Post-lock synthetic controls only. See POST.md. No parameters adjusted."""
from dataclasses import replace
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from common import (CAM, HERE, SCENES, BOUNDS, cache, alg, one, field, frames, export,
                    save, load, sha, source)
from checks import naive, assign
from audit import _table, _gain
from test386 import atom

CONTROLS = ('flat2', 'flat3', 'color', 'fixed', 'ncc')


def _blank(s, p):
    # Decision stage only uses the old residual, projected footprint and disparity.
    return replace(p, delta=p.opacity*(p.row['gray']-.2))


def _bench(s, before, folder):
    t = perf_counter()
    geom, ds, size, stats = alg._proposal(s, *s.anchors[0], ['joint'])
    fast = perf_counter()-t
    base = naive.render(CAM, before)
    gains = []
    target = s.photos[:, ::2]
    zero = np.sum((base[:, ::2]-target)**2)
    start = perf_counter()
    for i, (_, a, c) in enumerate(stats['joint']):
        row = {k: x[i] for k, x in geom.items()}
        row.update(alpha=a, gray=c)
        item = alg.Atom(row, None, None, None, {})
        f = alg.append(before, [item])
        q = naive.render(CAM, f)
        gains.append(zero-np.sum((q[:, ::2]-target)**2))
    slow = perf_counter()-start
    diff = np.max(abs(np.asarray(gains)-stats['joint'][:, 0]))
    report = dict(naive=slow, indexed=fast, sse_max=float(diff),
                  naive_slot=int(np.argmax(gains)), indexed_slot=int(np.argmax(stats['joint'][:, 0])),
                  count=len(ds))
    save(folder/'full.json', report)
    assert diff < 1.e-7 and report['naive_slot']==report['indexed_slot']


def _pair(out):
    m = one._geometry(CAM, 48, 32, np.array([48.]), 1.25)
    m.update(alpha=np.array([.5]), gray=np.array([.1]), id=np.array([0]),
             parent=np.array([-1]), born=np.array([0]))
    idx = cache.build(CAM, m)
    pair = [atom(idx, 100, 24, 65., 2., .8, .9), atom(idx, 102, 34, 69., 2., .8, .85)]
    obs = naive.render(CAM, alg.append(m, pair))
    report = {}
    for mode in ('guard','disjoint'):
        f, audit = alg.insert(CAM, obs, m, bounds=BOUNDS, method=mode)
        full = export(out/(mode+'.npz'), f)
        image = naive.render(CAM, full)
        gains = []
        for i in range(1, len(f['xyz'])):
            small = {k: np.delete(x, i, axis=0) for k, x in full.items()}
            gains.append(_gain(naive.render(CAM, small), image, obs).tolist())
        report[mode] = dict(add=len(gains), marginal=gains, trace=audit['decisions'],
                            sha=sha(out/(mode+'.npz')))
    save(out/'pair.json', report)


def predict(data, out):
    out.mkdir(exist_ok=False)
    ref = load(HERE/'archive/predictions.json')
    assert source()==ref['source']
    seals = {}
    for k in SCENES:
        fp = data/'inputs'/(k+'.npz')
        assert sha(fp)==ref['fields'][k]['input']
        photo, old = frames(fp)
        start = perf_counter()
        s = alg.prepare(CAM, photo, old, BOUNDS, 12, .2, None, cache.MAX_EVENTS)
        indexed = perf_counter()-start
        if k == '00':
            _bench(s, old, out)
            save(out/'index.json', dict(seconds=indexed))
        cand = {mode: [] for mode in alg.ARMS}
        for i, (u, v) in enumerate(s.anchors):
            bank = alg._proposal(s, u, v, ('joint', 'fixed', 'color', 'flat'))
            for mode in cand:
                cand[mode].append(alg._winner(s, i, bank, mode))
        # Repeat all old exported fields, not just the final count.
        with TemporaryDirectory(dir=out) as t:
            for mode, nominations in cand.items():
                accepted, trail = alg._select(s, nominations, mode)
                path = Path(t)/(mode+'.npz')
                export(path, alg.append(old, accepted))
                assert sha(path)==ref['fields'][k]['outputs'][mode]
        seals[k] = {}
        for mode in CONTROLS:
            nominations = cand['flat'] if mode.startswith('flat') else cand[mode]
            if mode=='flat2':
                nominations = [_blank(s, a) for a in nominations]
            accepted, trail = alg._select(s, nominations, 'guard')
            dest = out/(k+mode+'.npz')
            export(dest, alg.append(old, accepted))
            seals[k][mode] = sha(dest)
    _pair(out)
    save(out/'seals.json', dict(code=sha(Path(__file__)), fields=seals))
    print('matched 84 previous outputs, supplemental lock', sha(out/'seals.json'))


def score(data, out, dest):
    assert sha(out/'seals.json') == sha(HERE/'post/seals.json')
    lock = load(out/'seals.json')
    assert lock['code'] == sha(Path(__file__))
    rows, boundary = [], []
    dest.mkdir(exist_ok=False)
    for k in SCENES:
        photo, old = frames(data/'inputs'/(k+'.npz'))
        with np.load(data/'truth'/(k+'.npz'), allow_pickle=False) as f:
            targets = f['targets']
        for mode in ('guard', *CONTROLS):
            if mode=='guard':
                q, _ = alg.insert(CAM, photo, old, bounds=BOUNDS)
                with TemporaryDirectory(dir=out) as tmp:
                    p = Path(tmp)/'g.npz'
                    full = export(p, q)
                    assert sha(p)==load(HERE/'archive/predictions.json')['fields'][k]['outputs']['guard']
            else:
                p = out/(k+mode+'.npz')
                assert sha(p)==lock['fields'][k][mode]
                full = field.read(p)
            rec = assign.evaluate(CAM, old, full, targets)
            assert rec.pop('tp')==assign.flow(CAM, old, full, targets)
            tp = len(rec.pop('pairs'))
            image = naive.render(CAM, full)
            marginal_bad = 0
            for j in range(len(old['id']), len(full['id'])):
                reduced = {f: np.delete(a, j, axis=0) for f, a in full.items()}
                gain = _gain(naive.render(CAM, reduced), image, photo)
                marginal_bad += int(gain.min() <= 0.)
                if len(targets):
                    xyz = full['xyz'][j:j+1].astype(float)
                    uv = CAM.project(xyz)[0]
                    d = CAM.fx*CAM.base/xyz[0, 2]
                    errs = np.maximum(np.linalg.norm(targets[:, :2]-uv, axis=1), abs(targets[:, 2]-d))
                    if abs(errs.min()-1.) < 1.e-5:
                        boundary.append(dict(case=k, arm=mode, index=j-len(old['id']),
                                             nearest=int(errs.argmin()), error=float(errs.min())))
            rows.append(dict(case=k, arm=mode, tp=tp, **rec, bad=marginal_bad))
    _table(dest/'controls.csv', rows)
    save(dest/'boundary.json', boundary)
    stats = {}
    for mode in ('guard', *CONTROLS):
        counts = {n: sum(r[n] for r in rows if r['arm']==mode)
                  for n in ('nt', 'added', 'tp', 'fp', 'fn', 'bad')}
        stats[mode] = dict(counts, f1=2*counts['tp']/(counts['nt']+counts['added']))
    save(dest/'ablation.json', stats)
    print(stats)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('predict','score'))
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('dest', nargs='?', type=Path)
    a = parser.parse_args()
    if a.action == 'predict':
        predict(a.data, a.out)
    else:
        score(a.data, a.out, a.dest)
