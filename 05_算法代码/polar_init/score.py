"""Score all four fixed-support variants only after checking the six frozen predictions."""
import argparse
from pathlib import Path

import numpy as np

from archive import METHODS, SOURCE, load, signature, write_json


def transition(old, current, select):
    """All quantities conditional on membership of the original stratum."""
    before, after = old[select], current[select]
    return dict(n=len(after), mae_mm=float(after.mean()) if len(after) else None,
                improved=int((after < before).sum()), unchanged=int((after == before).sum()),
                worse=int((after > before).sum()), gross=int((after > 1000).sum()),
                new_gross=int(((before <= 1000) & (after > 1000)).sum()),
                rescued100=int(((before > 1000) & (after <= 100)).sum()),
                within20=int((after <= 20).sum()),
                retained20=int(((before <= 20) & (after <= 20)).sum()))


def stratum(error_mm, abs_d):
    # Order from fine, medium and large to gross; gross takes precedence.
    return np.where(error_mm > 1000, 3, np.searchsorted([1., 3.], abs_d))


def shape(ref, d, domain):
    edges = []
    for data in (ref, d):
        pairs = []
        for a, ok in [(data, domain), (data.T, domain.T)]:
            keep = ok[:, :-16] & ok[:, 16:]
            pairs.append(a[:, 16:][keep].astype('float64') - a[:, :-16][keep])
        edges.append(np.concatenate(pairs))
    target, est = edges
    err = abs(target - est)
    strong = abs(target) >= 4
    return dict(n=len(err), median_px=float(np.median(err)), p95_px=float(np.percentile(err, 95)),
                strong=int(strong.sum()), strong_sign=int(((est*target > 0) & strong).sum()),
                strong_target_px=float(np.median(abs(target[strong]))),
                strong_estimated_px=float(np.median(abs(est[strong]))),
                strong_median_px=float(np.median(err[strong])))


def evaluate(ref, base, main, controls, fb):
    d0 = base['disparity_px']
    valid = np.isfinite(d0)
    domain = valid & ref['q']
    edge = (d0 < 65) | (d0 >= 367)
    values = dict(sgbm=d0, edge=controls['edge_px'], plane=controls['plane_px'],
                  photo=main['disparity_px'])
    if not np.array_equal(values['edge'], np.where(edge, values['plane'], d0), equal_nan=True):
        raise ValueError('Wrong boundary-only control')
    zref = ref['depth_m'][domain]
    dref = ref['disparity_px'][domain]
    init = abs(1000 * (base['depth_m'][domain] - zref))
    state = stratum(init, abs(d0[domain] - dref))
    groups = dict(edge=edge[domain], anchor=main['anchor'][domain],
                  reverse_border=main['reverse_border'][domain])
    groups.update({'non_' + k: ~v for k, v in list(groups.items())})
    metrics = {}
    for key in METHODS:
        d = values[key]
        if not (np.array_equal(np.isfinite(d), valid) and np.isnan(d[~valid]).all()
                and np.all((d[valid] >= 64) & (d[valid] <= 367))):
            raise ValueError('Support or range changed')
        z = fb / d
        if key in ('sgbm', 'photo'):
            saved = (base if key == 'sgbm' else main)['depth_m']
            if not np.array_equal(z, saved, equal_nan=True):
                raise ValueError('Depth mismatch')
        residual = (z[domain] - zref) * 1000
        err = abs(residual)
        dd = abs(d[domain] - dref)
        new = stratum(err, dd)
        migration = np.bincount(4*state + new, minlength=16).reshape(4, 4)
        row = transition(init, err, slice(None))
        row.update(bias_mm=float(residual.mean()), rmse_mm=float(np.sqrt((residual**2).mean())),
                   median_abs_disparity_px=float(np.median(dd)), median_abs_mm=float(np.median(err)),
                   p95_abs_mm=float(np.percentile(err, 95)), p99_abs_mm=float(np.percentile(err, 99)),
                   migration=migration.tolist(), shape=shape(ref['disparity_px'], d, domain),
                   strata=[transition(init, err, state == k) for k in range(4)],
                   groups={k: transition(init, err, v) for k, v in groups.items()})
        metrics[key] = row
    return dict(q=int(ref['q'].sum()), methods=metrics)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def run(src, out, reference, dest):
    lock = load(SOURCE / 'predictions.json')
    if signature(out / 'predictions.json') != signature(SOURCE / 'predictions.json'):
        raise ValueError('Not the frozen E044 run')
    paths = {}
    for key, view in lock['views'].items():
        name = key + '.npz'
        paths[key] = dict(input=src / 'inputs' / name, sgbm=src / 'predictions' / name,
                          prediction=out / 'predictions' / name, controls=out / 'controls' / name)
        for label, path in paths[key].items():
            if signature(path) != view[label + '_sha256']:
                raise ValueError(f'Wrong {label} for {key}')
    if set(paths) != {s + suffix for s in 'ABC' for suffix in ('_30', '_270')}:
        raise ValueError('Incomplete predictions')
    old = load(SOURCE.parent / 'E042/scores.json')
    result = {}
    for key, files in paths.items():
        pose = old[key[0]]
        path = reference / (key[0] + '.npz')
        if signature(path) != pose['reference_sha256']:
            raise ValueError('E042 reference mismatch')
        with np.load(files['input']) as cam:
            fb = cam['K'][0, 0] * cam['baseline_m'].item()
        item = evaluate(read(path), read(files['sgbm']), read(files['prediction']),
                        read(files['controls']), fb)
        expected = pose['views'][key]['sgbm']
        if item['q'] != pose['q'] or any(item['methods']['sgbm'][k] != v
                                         for k, v in expected.items()):
            raise ValueError(f'Cannot reproduce E042 for {key}')
        result[key] = item
        print(key, {m: round(s['mae_mm'], 3) for m, s in item['methods'].items()}, flush=True)
    if dest.exists():
        raise FileExistsError(dest)
    write_json(dest, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('e042_run', 'e044_run', 'e042_eval', 'dest'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.e042_run, args.e044_run, args.e042_eval, args.dest)
