"""R267. Score only after the image-only lock is committed."""
import sys

from scipy.ndimage import label

from freeze import (Path, HERE, BOX, BOXES, INPUTS, SOURCE, batches, csv,
                    load, need, np, signature, signed, write_json)


def table(rows, file):
    with file.open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.11g}' if isinstance(v, float) else v for k, v in row.items()})


def targets(i, box, base, frozen):
    pair = box['pair']
    scores = load(SOURCE.parent/'E042/scores.json')
    with signed(base/'eval'/(pair[0]+'.npz'), scores[pair[0]]['reference_sha256']) as scan:
        q, z, ref = scan['q'].astype(bool), scan['depth_m'].astype(float), scan['disparity_px'].astype(float)
    with signed(base/'run/predictions'/(pair+'.npz'), load(INPUTS)['views'][pair]['sgbm_sha256']) as s:
        d, depth = s['disparity_px'], s['depth_m'].astype(float)
    with np.load(frozen/(pair+'.npz')) as p:
        photo = p['disparity_px']
        protected = p['protected'] | p['fallback'] | p['anchor']
    top = int(box['first_row'])
    region = np.s_[top:top+64, 400:1904]
    labels, count = label((q & np.isfinite(d) & (abs(depth-z) > 1))[region])
    take = []
    for k in range(1, count+1):
        y, x = np.nonzero(labels == k)
        x, y = x+400, y+top
        if (x.min(), x.max(), y.min(), y.max(), len(x)) == tuple(
                int(box[j]) for j in ('xmin', 'xmax', 'ymin', 'ymax', 'n')):
            take.append((y, x))
    need(len(take) == 1, 'component')
    y, x = take[0]
    need(not protected[y, x].any(), 'unexpected guard or anchor')
    with np.load(frozen/f'box{i}.npz') as rec:
        f = dict(rec)
    fb = float(f.pop('fb'))
    need((abs(fb/photo[y, x].astype(float)-z[y, x]) <= 1).sum() == int(box['rescued']), 'P count')
    step = 1 if i == 4 else 4
    mask = (x % step == 0) & (y % step == 0)
    y, x = y[mask], x[mask]
    idx = np.searchsorted(f['y']*d.shape[1]+f['x'], y*d.shape[1]+x)
    a = {k: v[idx] for k, v in f.items()}
    for k, v in [('x', x), ('y', y), ('s', d[y, x]), ('p', photo[y, x])]:
        need(np.array_equal(a[k], v), k)
    a.update(z=z[y, x], ref=ref[y, x])
    return a, fb, (q, z, ref)


def summarize(tag, a, fb, stats, results):
    n = len(a['x'])
    need((a['lo'] > 0).all(), 'singular unregularized covariance')
    fields = {k: a[k] for k in ('n', 'lo', 'cond', 'l1', 'neg', 'ess', 'max_abs', 'mean',
                                 'raw', 'pos_z', 'ref', 'dmin', 'dmax', 'err', 'sumerr')}
    fields.update(cond0=a['hi']/a['lo'], ess_fraction=a['ess']/a['n'],
                  margin=a['raw']-fb/(a['z']-1),
                  sign_gain=a['raw']-a['pos_z'], replay_error=abs(a['replay']-a['p']))
    m = a['neg'] > 0
    if m.any():
        fields['neg_d'] = a['neg_z'][m]/a['neg'][m]
    for key, v in fields.items():
        stats.append(dict(block=tag, key=key, n=len(v), low=v.min(), median=np.median(v),
                          high=v.max(), mean=v.mean()))
    for k in ('p', 'flat', 'pos', 'win'):
        d = a[k].astype(float)
        de = abs(d-a['ref'])
        ze = abs(fb/d-a['z'])
        prefix = k if k != 'p' else 'replay'
        results.append(dict(block=tag, method=k, n=n, mean_d=d.mean(), mae_px=de.mean(),
                            le1px=(de <= 1).sum(), mae_m=ze.mean(), gt1m=(ze > 1).sum(),
                            limit=a[prefix+'_limit'].sum(), back=a[prefix+'_back'].sum(),
                            outside=((d < a['dmin']) | (d > a['dmax'])).sum(),
                            raw_outside=a['outside'].sum(), with_neg=m.sum()))


def decompose(a, fb, truth, seed, stats):
    q, z, ref = truth
    h, w = seed.shape
    n = len(a['x'])
    # Per-anchor accumulators over the 1,407 windows. Counts are reuses, not replicates.
    data = np.zeros((8, h*w))
    bounds = []
    for ii, r, ax, ay, d, use, alpha, f in batches(seed, a['x'], a['y'], a['r']):
        need(r == 324 and np.allclose(a['raw'][ii], f['raw'], atol=1e-8, rtol=0), 'B kernel')
        delta = d-a['ref'][ii, None]
        signed_delta = alpha*delta
        data[:, ay*w+ax] += np.stack([
            use.sum(0), alpha.sum(0), abs(alpha).sum(0), signed_delta.sum(0),
            abs(signed_delta).sum(0), np.maximum(alpha, 0).sum(0),
            (use/f['n'][:, None]*delta).sum(0),
            (np.maximum(alpha, 0)*delta/(1+a['neg'][ii, None])).sum(0)])
        # Largest attainable raw reduction from m arbitrary replacements in [64,368].
        # No adaptation of the support, x,y, radius or ridge. Relax the upper endpoint.
        gain = np.where(alpha >= 0, alpha*(d-64), alpha*(d-368))
        gain.sort(axis=1)
        best = np.cumsum(gain[:, ::-1], axis=1)
        gap = a['raw'][ii] - fb/(a['z'][ii]-1) - 4e-5
        m = f['n']//100
        drop = best[np.arange(len(ii)), m-1]
        needed = (best < gap[:, None]).sum(1)+1
        need((needed <= f['n']).all(), 'unattainable bound')
        # Until this first possible crossing, the upper offset cap itself stays above the gate.
        min_cap = f['mean']-304*needed/f['n']+.35*r
        need((min_cap > fb/(a['z'][ii]-1)+4e-5).all(), 'upper clipping')
        bounds.append(dict(drop1=best[:, 0], drop_pct=drop, gap=gap,
                           still=gap-drop, min_changes=needed, min_fraction=needed/f['n']))
    for k in bounds[0]:
        v = np.concatenate([b[k] for b in bounds])
        stats.append(dict(block=4, key=k, n=n, low=v.min(), median=np.median(v),
                          high=v.max(), mean=v.mean()))
    take = data[0] > 0
    y, x = np.unravel_index(np.flatnonzero(take), seed.shape)
    d = seed[y, x].astype(float)
    count, mass, l1, bias, absolute, positive, flat, pos_bias = data[:, take]
    ok = q[y, x]
    local = np.where(ok, d-ref[y, x], 0.)
    own = mass*local
    structure = np.where(ok, bias-own, 0.)
    unknown = np.where(ok, 0., bias)
    gross = ok & (abs(fb/d-z[y, x]) > 1)
    need(count.sum() == 36516737 and np.isclose(mass.sum(), n), 'links')
    for total, target in [(bias, 'raw'), (flat, 'mean'), (pos_bias, 'pos_z')]:
        need(abs(total.sum()-(a[target]-a['ref']).sum()) < 1e-6, 'bias decomposition')
    rows = []
    grouping = dict(all=np.zeros_like(x), d32=d.astype(int)//32*32, y64=y//64*64,
                    q=np.select([~ok, gross, abs(local) <= 1], [-1, 2, 0], default=1),
                    band=np.select([y < 288, y >= 352], [-1, 1], default=0))
    for key, ids in grouping.items():
        for v in np.unique(ids):
            m = ids == v
            out = dict(group=key, lower_or_id=v, distinct=m.sum(), links=int(count[m].sum()),
                       unique_q=(ok & m).sum(), unique_gross=(gross & m).sum(),
                       links_q=int(count[m & ok].sum()), links_gross=int(count[m & gross].sum()),
                       mean_d=np.average(d[m], weights=count[m]), ymin=y[m].min(), ymax=y[m].max())
            for name, vec in dict(mass=mass, l1=l1, positive=positive, bias=bias, absolute=absolute,
                                  own=own, structure=structure, unknown=unknown,
                                  flat=flat, pos_bias=pos_bias).items():
                out[name] = vec[m].sum()/n
            rows.append(out)
    return rows


def main(base, frozen, out):
    lock = load(HERE/'freeze.json')
    need(lock['code'] == signature(HERE/'freeze.py') and lock['boxes'] == signature(BOXES)
         and lock['inputs'] == signature(INPUTS), 'provenance')
    for file, sha in lock['files'].items():
        need(signature(frozen/file) == sha, file)
    out.mkdir(parents=True, exist_ok=False)
    stats, results = [], []
    for i, box in enumerate(BOX, 1):
        a, fb, truth = targets(i, box, base, frozen)
        summarize(i, a, fb, stats, results)
        if i == 4:
            for y in (288, 304):
                m = (a['y'] >= y) & (a['y'] < y+16)
                summarize(f'4_{y}', {k: v[m] for k, v in a.items()}, fb, stats, results)
            with np.load(frozen/'B_270_seed.npz') as seed:
                groups = decompose(a, fb, truth, seed['seed'], stats)
    table(stats, out/'stats.csv')
    table(results, out/'scores.csv')
    table(groups, out/'groups.csv')
    refs = {f.name: signature(f) for f in sorted(out.glob('*.csv'))}
    refs.update({k: signature(HERE/k) for k in ['freeze.json', 'score.py']})
    refs['E042'] = signature(SOURCE.parent/'E042/scores.json')
    write_json(out/'lock.json', refs)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
