"""Post hoc check of B high-disparity anchors. Optional local input, no new predictions."""
import sys

from scipy.ndimage import label

from score import targets, table
from freeze import (Path, HERE, BOX, BOXES, INPUTS, SOURCE, csv, load, need, np,
                    signature, write_json)


def components(mask, seed, q, roi):
    tags, n = label(mask, np.ones((3, 3)))
    rows = []
    for key, selection in [('all', mask), ('outside', mask & ~roi), ('inside_no_q', mask & roi & ~q),
                           ('q', mask & q)]:
        y, x = np.nonzero(selection)
        if len(y):
            rows.append(dict(region=key, n=len(y), xmin=x.min(), xmax=x.max(),
                             ymin=y.min(), ymax=y.max(), dmin=seed[y, x].min(),
                             dmax=seed[y, x].max()))
    count = np.bincount(tags[mask])[1:]
    # All unordered horizontal, vertical and diagonal adjacent pairs.
    differences = []
    for dy, dx in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        shifted = np.roll(mask, (dy, dx), axis=(0, 1))
        y, x = np.nonzero(mask & shifted)
        need((y >= dy).all() and (x >= dx).all() and (x-dx < mask.shape[1]).all(), 'wrap')
        differences.extend(abs(seed[y, x].astype(float)-seed[y-dy, x-dx]))
    result = dict(components=n, largest=sorted(count.tolist(), reverse=True)[:5],
                  singletons=int((count == 1).sum()), adjacent=len(differences),
                  adjacent_le1p5=int((np.array(differences) <= 1.5).sum()),
                  median_delta=float(np.median(differences)))
    return rows, result


def independently(a, seed):
    """Every 50th target. Solve intercept and both slopes in target-centered units."""
    errors = []
    for j in range(0, len(a['x']), 50):
        u, v, r = (int(a[k][j]) for k in ('x', 'y', 'r'))
        y0, x0 = max(0, v-r), max(0, u-r)
        y, x = np.nonzero(np.isfinite(seed[y0:v+r+1, x0:u+r+1]))
        x += x0
        y += y0
        d = seed[y, x].astype(float)
        n = len(x)
        design = np.column_stack([np.ones(n), (x-u)/r, (y-v)/r])
        gram = design.T @ design + np.diag([0., .01*n, .01*n])
        alpha = design @ np.linalg.solve(gram, [1., 0., 0.])
        ref = (1+(x-a['mx'][j])*a['bx'][j]+(y-a['my'][j])*a['by'][j])/n
        drop = np.maximum(alpha*(d-64), alpha*(d-368))
        k = int(np.argmax(drop))
        copy = d.copy()
        copy[k] = 64 if alpha[k] >= 0 else 368
        fit = lambda val: np.linalg.solve(gram, design.T @ val)[0]
        m = n//100
        part = np.partition(drop, n-m)[-m:].sum()
        errors.append([abs(alpha-ref).max(), abs(fit(d)-a['raw'][j]),
                       abs(fit(d)-fit(copy)-drop[k]), abs(part-np.sort(drop)[-m:].sum())])
        need(part < a['raw'][j]-float(a['threshold'][j])-4e-5, 'bound')
    need(np.max(errors) < 1e-8, 'independent checks')
    return dict(n=len(errors), max_errors=np.max(errors, axis=0).tolist())


def extra(base, frozen, out):
    out.mkdir(parents=True, exist_ok=False)
    for file, sha in load(HERE/'freeze.json')['files'].items():
        need(signature(frozen/file) == sha, file)
    a, fb, (q, z, ref) = targets(4, BOX[3], base, frozen)
    a['threshold'] = fb/(a['z']-1)
    with np.load(frozen/'B_270_seed.npz') as arc:
        seed = arc['seed']
    # The largest individual window contains as many anchors as the entire union.
    j = np.argmax(a['n'])
    roi = np.zeros_like(q)
    roi[32:1184, 400:1904] = True
    yy, xx = np.ogrid[:q.shape[0], :q.shape[1]]
    major = (abs(xx-a['x'][j]) <= 324) & (abs(yy-a['y'][j]) <= 324)
    need(np.isfinite(seed[major]).sum() == a['n'][j] == 37179, 'maximal window')
    high = major & (seed >= 256)
    y, x = np.nonzero(high)
    d = seed[y, x].astype(float)
    need(len(d) == 1983 and (fb/d[q[y, x]] < z[y, x][q[y, x]]-1).all(), 'high')
    rows, info = components(high, seed, q, roi)
    table(rows, out/'spatial.csv')
    xx = x[None, :]-a['x'][:, None]
    yy = y[None, :]-a['y'][:, None]
    need(max(abs(xx).max(), abs(yy).max()) <= 324, 'shared')
    alpha = (1+(x-a['mx'][:, None])*a['bx'][:, None]
             +(y-a['my'][:, None])*a['by'][:, None])/a['n'][:, None]
    need(alpha.min() > 0, 'sign')
    bias = (alpha*(d-a['ref'][:, None])).sum(1)
    known = alpha[:, q[y, x]]
    known_bias = (known*(d[q[y, x]]-a['ref'][:, None])).sum(1)
    stats = dict(fraction=len(d)/a['n'], mass=alpha.sum(1), bias=bias,
                 remaining=a['raw']-a['ref']-bias, known_bias=known_bias,
                 unknown_bias=bias-known_bias, uniform=(d.sum()-len(d)*a['ref'])/a['n'],
                 positive=bias/(1+a['neg']), ratio=alpha.sum(1)*a['n']/len(d))
    table([dict(key=k, low=v.min(), median=np.median(v), high=v.max(), mean=v.mean())
           for k, v in stats.items()], out/'shared.csv')
    info.update(independent=independently(a, seed))
    info.update(hashes={k: signature(out/k) for k in ('shared.csv', 'spatial.csv')})
    info['hashes'].update({k: signature(HERE/k) for k in ('extra.py', 'lock.json')})
    write_json(out/'extra.json', info)


def check():
    for k, sha in load(HERE/'lock.json').items():
        need(signature(HERE/k if k != 'E042' else SOURCE.parent/'E042/scores.json') == sha, k)
    lock = load(HERE/'freeze.json')
    for k, file in [('boxes', BOXES), ('code', HERE/'freeze.py'), ('inputs', INPUTS)]:
        need(signature(file) == lock[k], k)
    if len(sys.argv) > 1:
        extra(*map(Path, sys.argv[1:]))
        return
    for k, sha in load(HERE/'extra.json')['hashes'].items():
        need(signature(HERE/k) == sha, k)

    def read(name):
        with (HERE/(name+'.csv')).open(encoding='utf8') as stream:
            return list(csv.DictReader(stream))

    rows = read('groups')
    total = rows[0]
    for group in ['d32', 'q', 'y64', 'band']:
        subset = [r for r in rows if r['group'] == group]
        for k in ['distinct', 'links', 'unique_q', 'unique_gross', 'mass', 'positive', 'bias',
                  'own', 'structure', 'unknown', 'flat', 'pos_bias', 'absolute']:
            need(abs(sum(float(r[k]) for r in subset)-float(total[k])) < 1e-7, (group, k))
        for r in subset:
            need(abs(sum(float(r[k]) for k in ['own', 'structure', 'unknown'])-float(r['bias']))
                 < 1e-7, 'additivity')
    hi = [r for r in rows if r['group'] == 'd32' and int(r['lower_or_id']) >= 256]
    need(sum(int(r['links']) for r in hi) == 1983*1407, 'common')
    lookup = {r['key']: float(r['mean']) for r in read('shared')}
    for key, col in [('mass', 'mass'), ('bias', 'bias'), ('unknown_bias', 'unknown'),
                     ('uniform', 'flat'), ('positive', 'pos_bias')]:
        need(abs(sum(float(r[col]) for r in hi)-lookup[key]) < 1e-7, key)
    scores = read('scores')
    for r in scores:
        gross = int(r['n']) if r['block'].startswith('4') and r['method'] != 'flat' else 0
        need(int(r['gt1m']) == gross and int(r['back']) == 0, r)
    stats = {(r['block'], r['key']): r for r in read('stats')}
    for k in ['l1', 'cond0', 'cond']:
        need(float(stats['4', k]['high']) < float(stats['3', k]['low']), k)
    need(float(stats['4', 'still']['low']) > 12.68, 'bound')
    print('R267 checks passed')


if __name__ == '__main__':
    check()
