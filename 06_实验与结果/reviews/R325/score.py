"""只验封、取冻结参考与分区、聚合。不改变任何预测。"""
import csv
from pathlib import Path
import sys
import numpy as np
from predict import read, sha, PAIRS, TOPS, grid, HERE, REC
from independent.verify import verify

sys.path.insert(0, str(HERE.parent/'R278'))
from terrain278 import masks


def mean(x):
    return float(x.mean()) if x.size else np.nan


def curvature(dt, use, y, x, shifts):
    estimates = []
    for shift in shifts:
        ix = y[:, None]+shift, x[:, None]+[-4, 0, 4]
        a, b, c = dt[ix].T
        estimates.append(np.where(use[ix].all(1), a-2*b+c, np.nan))
    n = np.isfinite(estimates).sum(0)
    return np.where(n > 0, np.nansum(estimates, axis=0)/np.maximum(1, n), np.nan)


def load_samples(polar, run, key, terrain):
    with np.load(run/(key+'.npz'), allow_pickle=False) as f:
        a = dict(f)
    fb = a.pop('fb').item()
    x, y, d = a['x'], a['y'], a['d']
    assert np.array_equal(x, np.tile(grid()[1], 6))
    assert np.array_equal(y, np.concatenate([grid()[0]+top for top in TOPS]))
    ix = y[:, None], x[:, None]+[0, 4]
    path = polar/'eval'/(key[0]+'.npz')
    assert sha(path) == read(REC/'E042/scores.json')[key[0]]['reference_sha256']
    with np.load(path, allow_pickle=False) as f:
        q = f['q'].astype(bool)
        dt = f['disparity_px'].astype(float)
        t = np.where(q[ix], f['depth_m'][ix], np.nan).astype(float)
    path = polar/'run/predictions'/(key+'.npz')
    assert sha(path) == read(REC/'E044/predictions.json')['views'][key]['sgbm_sha256']
    with np.load(path, allow_pickle=False) as f:
        assert np.array_equal(d, f['disparity_px'][ix], equal_nan=True)
        z0 = f['depth_m'][ix].astype(float)
    # 以归档值核验双精度重建原分层没有越过任何门槛。
    assert (t[q[ix]] > 0).all() and np.isfinite(t[q[ix]]).all()
    assert np.array_equal(abs(d-fb/t) <= 1, (abs(d-dt[ix]) <= 1) & q[ix])
    assert np.array_equal(abs(z0-t) > 1, abs(fb/d-t) > 1)
    a.update(t=t, fb=np.full(len(x), fb), raw=d)
    for m in ('P', 'Q'):
        c = a[m+'coef']
        a[m] = d+c[:, :, 0]
        a[m+'4'] = a[m][:, 0]+.8*c[:, 0, 1]+.64*c[:, 0, 3]
        assert np.array_equal(np.isfinite(a[m]), np.isfinite(d))
        assert np.all(np.abs(a[m+'4']-d[:, 0])[np.isfinite(d[:, 0])] <= .80000001)
    for area, region in [('terrain', terrain), ('full', np.ones_like(q))]:
        use = q & region
        k = curvature(dt, use, y, x, [-2, 2])
        split = np.nanmedian(abs(k))
        assert np.isfinite(split)
        a[area] = region[ix]
        a[area+'K'] = k
        a[area+'K0'] = curvature(dt, use, y, x, [0])
        a[area+'cut'] = np.full(len(x), split)
    return a


def score(a, key, area):
    d, t, terrain = a['d'], a['t'], a[area]
    fb = a['fb'][0]
    assert (a['fb'] == fb).all()
    u = np.isfinite(t) & terrain
    v = u & np.isfinite(d)
    v0 = v[:, 0]
    gross = abs(fb/d-t) > 1
    fine = v & ~gross & (abs(d-fb/t) <= 1)
    f0, pair = fine[:, 0], fine.all(1)
    label = dict(area=area, pair=key)
    rows, bins = [], []
    for m in ('raw', 'pc', 'P', 'Q'):
        z = fb / a[m]
        bad = abs(z[:, 0]-t[:, 0]) > 1
        e = abs(z[:, 0]-t[:, 0])
        gap = t[:, 1]-t[:, 0]
        a[m+'ind'] = abs(z[:, 1]-z[:, 0]-gap)
        at4 = a.get(m+'4', a[m][:, 1])
        a[m+'same'] = abs(fb/at4-z[:, 0]-gap)
        values = dict(n=v0.sum(), mae=mean(e[v0]), bad0=(gross[:, 0]&v0).sum(),
                      bad=(bad&v0).sum(), into=(bad&~gross[:, 0]&v0).sum(),
                      into_fine=(bad&f0).sum(), n_fine=f0.sum(), fine_mae=mean(e[f0]),
                      n_pair=pair.sum(), ind_mae=mean(a[m+'ind'][pair]),
                      same_mae=mean(a[m+'same'][pair]))
        independent = verify(t, d, a[m], at4, fb, terrain)
        assert independent.keys() == values.keys()
        for name, val in values.items():
            np.testing.assert_allclose(val, independent[name], rtol=0., atol=1.e-12,
                                       equal_nan=True)
        row = dict(**label, method=m, grid=terrain[:, 0].sum(), q=u[:, 0].sum(),
                   both_q=u.all(1).sum(), both_raw=v.all(1).sum())
        for col, val in values.items():
            if col == 'same_mae' and m in ('raw', 'pc'):
                val = np.nan
            row[col+'_mm' if 'mae' in col else col] = 1000*val if 'mae' in col else val
        rows.append(row)
    k, k0, cut = (a[area+tag] for tag in ('K', 'K0', 'cut'))
    model = 1.28*a['Qcoef'][:, 0, 3]
    info = a['Qinfo'][:, 0]
    measured = np.isfinite(k)
    split = np.median(info[pair & measured]) if (pair & measured).any() else np.nan
    for which, mask, ref in [
            ('all', np.ones(len(d), bool), k), ('missing', ~measured, k),
            ('high', abs(k) > cut, k), ('low', abs(k) <= cut, k),
            ('strong', measured & (info > split), k), ('weak', measured & (info <= split), k),
            ('shared', np.isfinite(k0), k0)]:
        b = pair & mask
        use = b & np.isfinite(ref)
        group = dict(**label, group=which, n=b.sum(), nk=use.sum(),
                     split_px=cut[0] if key != 'pool' else np.nan, info_cut=split,
                     k_mae_px=mean(abs(model[use]-ref[use])), zero_mae_px=mean(abs(ref[use])),
                     concordant=mean(model[use]*ref[use] > 0), info_mean=mean(info[b]))
        for name in ('Pind', 'Qind', 'Psame', 'Qsame'):
            group[name+'_mm'] = 1000*mean(a[name][b])
        bins.append(group)
    ready = v0 & ~a['Pskip'][:, 0]
    diag = dict(**label, n=v0.sum(), full=(v0 & a['Pfull'][:, 0]).sum(),
                skip=(v0 & a['Pskip'][:, 0]).sum(), n_pair=pair.sum(),
                support4=(pair & a['Puse4'][:, 0]).sum(),
                cheaper=(ready & (a['Qloss'][:, 0] < a['Ploss'][:, 0])).sum())
    for m in ('P', 'Q'):
        diag[m+'loss'] = mean(a[m+'loss'][ready, 0])
        diag[m+'bound'] = (v0 & a[m+'bound'][:, 0]).sum()
        diag[m+'tries'] = mean(a[m+'steps'][ready, 0])
    return rows, bins, diag


def main(polar, run, dest):
    lock = read(HERE/'seal.json')
    assert lock == read(run/'seal.json')
    assert set(lock['files']) == {k+'.npz' for k in PAIRS}
    for base, field in [(HERE, 'code'), (run, 'files')]:
        for name, value in lock[field].items():
            assert sha(base/name) == value, name
    parts = {}
    for s in 'ABC':
        terrain = masks(s)['lower']
        for key in [k for k in PAIRS if k[0] == s]:
            parts[key] = load_samples(polar, run, key, terrain)
    parts['pool'] = {n: np.concatenate([a[n] for a in parts.values()]) for n in parts['A_30']}
    tables = dict(metrics=[], strata=[], support=[])
    for area in ('terrain', 'full'):
        for key, a in parts.items():
            rows, bins, diag = score(a, key, area)
            tables['metrics'].extend(rows)
            tables['strata'].extend(bins)
            tables['support'].append(diag)
    dest.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        with (dest/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator='\n')
            writer.writeheader()
            for row in table:
                writer.writerow({k: (format(v, '.10g') if np.isfinite(v) else 'NA')
                                 if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
    print('verified', len(tables['metrics']), 'rows including both pooled comparisons')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('checks required')
    main(*map(Path, sys.argv[1:]))
