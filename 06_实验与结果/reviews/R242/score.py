"""R242 scoring. No optimizer, GPU, shape fitting or new forecasts."""
import csv
import sys
from pathlib import Path
from itertools import product
import numpy as np

from common import (E49, HERE, REC, KEYS, INIT, TOPS, LOCK, PHOTO, ARMS, verify, need,
                    opened, frozen, interior, load, save, sha)
from score49 import borders

LAYERS = ('fine', 'mid', 'gross')
BORDERS = ('smooth', 'jump', 'unknown')
READS = ('center', 'depth', 'disparity', 'plane', 'local')
FLAGS = ('flat', 'nonpositive', 'local_singular', 'local_invalid', 'mean_bad', 'plane_bad')


def certify(pred):
    manifest = load(HERE / 'predictions.json')
    need(manifest['source'] == verify(), 'predictor drift')
    need(sha(pred / 'predictions.json') == sha(HERE / 'predictions.json'), 'local manifest')
    need(set(manifest['blocks']) == set(LOCK['blocks']), 'missing predictions')
    for tag, block in manifest['blocks'].items():
        need(sha(pred / (tag + '.npz')) == block['hash'], 'changed prediction '+tag)
    return manifest['blocks']


def collect(key, init, base, src, pred, locks):
    info = load(REC / 'E042/scores.json')[key[0]]
    with opened(base / 'eval' / (key[0]+'.npz'), info['reference_sha256']) as f:
        q = f['q'].astype(bool)
        z = f['depth_m'].astype(float)
        d = f['disparity_px'].astype(float)
    edge = borders(z, q)
    with opened(base / 'run/predictions' / (key+'.npz'), PHOTO[key]['sgbm_sha256']) as f:
        z42 = f['depth_m'].astype(float)
        d42 = f['disparity_px'].astype(float)
    blocks, nq = [], 0
    for top in TOPS:
        tag = f'{key}_{init}_{top}'
        sl = slice(top, top+96)
        nq += int(interior(q[sl]).sum())
        with frozen(src, tag, 'init') as f:
            mask = f['mask'].astype(bool)
            all_use = interior(mask)
            target = all_use & q[sl]
            need(np.array_equal(target, interior(q[sl] & np.isfinite(z42[sl]))), 'domain')
            active = target[mask]
            p = dict(z=z[sl][target], d=d[sl][target], edge=edge[sl][target],
                     d42=d42[sl][target], z42=z42[sl][target],
                     zero_center=f['raw'][active].astype(float))
            original = dict(zero=f['zero'][target].astype(float))
        with frozen(src, tag, 'M') as f:
            p['M_center'] = f['pos'][active, 2].astype(float)
            original['M'] = f['z'][target].astype(float)
        with opened(pred / (tag+'.npz'), locks[tag]['hash']) as f:
            for name in f.files:
                p[name] = f[name][target[all_use]]
        for arm in ARMS:
            need(p[arm+'_auditable'].all(), 'coverage')
            need(np.array_equal(p[arm+'_depth'], original[arm]), 'old depth')
            for method in READS:
                val = p[arm+'_'+method]
                need((np.isfinite(val) & (val > 0)).all(), 'invalid output')
        blocks.append(p)
    full = {k: np.concatenate([p[k] for p in blocks]) for k in blocks[0]}
    full['layer'] = np.where(abs(full['z42']-full['z']) > 1, 2,
                             (abs(full['d42']-full['d']) > 1).astype(int))
    return full, nq


def rows(name, data, qn, original, coverage):
    key, init, arm = name
    base = dict(pair=key, init=init, state=arm)
    old = coverage[key, init]
    n = len(data['z'])
    need((qn, n, n) == tuple(int(old[f]) for f in ('q', 'fixed', 'intersect')), 'coverage')
    raw = abs(data['zero_center'] - data['z'])
    def val(k):
        return data[arm+'_'+k]

    errors = {method: abs(val(method) - data['z']) for method in READS}
    cov = dict(**base, q=qn, fixed=n, covered=int(val('auditable').sum()),
               high=int(val('conflict').sum()), **{k: int(val(k).sum()) for k in FLAGS})
    domains = dict(all=np.ones(n, bool))
    domains.update({k: data['layer'] == i for i, k in enumerate(LAYERS)})
    domains.update({k: data['edge'] == i for i, k in enumerate(BORDERS)})
    trials = []
    for layer, use in domains.items():
        good, bad = raw[use] <= .02, raw[use] > 1
        for method, err in errors.items():
            a = err[use]
            b = a <= .02
            t = a > 1
            mae = float(a.mean()) if len(a) else None
            counts = dict(n=len(a), orig20=int(good.sum()), keep20=int((good & b).sum()),
                          lt20=int(b.sum()), gross=int(t.sum()), orig_gross=int(bad.sum()),
                          remain_gross=int((bad & t).sum()), new_gross=int((~bad & t).sum()))
            if method in ('center', 'depth'):
                view = 'center' if method == 'center' else 'read'
                mode = 'raw' if arm == 'zero' and view == 'center' else arm
                e = original[key, init, view, mode, layer]
                need(int(e['n']) == len(a), 'n mismatch')
                if len(a):
                    need(float(e['mae']) == mae, 'old MAE')
                    need(all(int(e[k]) == v for k, v in counts.items()), 'old counts')
            trials.append(dict(**base, method=method, layer=layer, **counts,
                               new20=int((~good & b).sum()), mae_mm=1000*mae if len(a) else None))
    strata = []
    for layer, edge, high in product(LAYERS, BORDERS, (False, True)):
        use = domains[layer] & domains[edge] & (val('conflict') == high)
        sums = {k+'_sum_mm': float(a[use].sum())*1000 for k, a in errors.items()}
        strata.append(dict(**base, layer=layer, edge=edge, high=int(high), n=int(use.sum()),
                           **sums, plane_center_mm=(sums['plane_sum_mm']-sums['center_sum_mm'])/n,
                           plane_depth_mm=(sums['plane_sum_mm']-sums['depth_sum_mm'])/n))
    return trials, strata, cov


def table(path, keys):
    with path.open(encoding='utf8', newline='') as f:
        return {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}


def write(path, records):
    with path.open('x', encoding='utf8', newline='') as f:
        out = csv.DictWriter(f, records[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def score(base, src, pred, output):
    locks = certify(pred)
    output.mkdir(parents=True)
    old = table(E49 / 'trials.csv', ('pair', 'init', 'view', 'mode', 'layer'))
    coverage = table(E49 / 'coverage.csv', ('pair', 'init'))
    records, strata, cov = [], [], []
    for key, init in product(KEYS, INIT):
        data, qn = collect(key, init, base, src, pred, locks)
        for arm in ARMS:
            t, s, c = rows((key, init, arm), data, qn, old, coverage)
            records.extend(t)
            strata.extend(s)
            cov.append(c)
        print(key, init, qn, len(data['z']), flush=True)
    write(output / 'trials.csv', records)
    write(output / 'strata.csv', strata)
    write(output / 'coverage.csv', cov)
    save(output / 'receipt.json', dict(numpy=np.__version__, plan='7ec5069', lock='ab8f5c5',
         source={k: sha(HERE / k) for k in ('predictions.json', 'score.py')},
         original_manifest=sha(E49 / 'manifest.json'),
         tables={k: sha(output / k) for k in ('coverage.csv', 'trials.csv', 'strata.csv')}))


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit('score.py E042_LOCAL E049_DIR LOCKED_PREDICTIONS NEW_FOLDER')
    score(*map(Path, sys.argv[1:]))
