"""只解码锁定预测和本树复算。作全格/定点/逐票对照并保留非一致项。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from locked import (HERE, TMP, ROOT, LAB, RUN, PAIRS, STARTS, checked, gate,
                    require, load, save)
from source import read
from account import add, aggregate, ballot, direct

SCORE_SHA = '406fd737656d9538373af5de0e3832657413d8895c1d7d57dd14372e89e4c764'
MODES = 'DFVIX'
STATES = 'absent behind outside invalid missing rough occluded agree conflict'.split()


def after_gate():
    obj = gate()
    require(obj['settings']['states'] == STATES, 'state codes')
    for name, sha in obj['settings']['code'].items():
        checked(ROOT / name, sha)
    checked(LAB / 'e57/scores.json', SCORE_SHA)
    return obj


def differences(box, kind, a, b):
    require(a.shape == b.shape, kind)
    ok, ref = np.isfinite(a), np.isfinite(b)
    v = ok & ref
    diff = np.abs(a[v]-b[v])
    item = box.setdefault(kind, {})
    item['max_abs'] = max(item.get('max_abs', 0.), float(diff.max(initial=0)))
    add(item, dict(total=int(a.size), finite_both=int(v.sum()),
                   independent_only=int((ok & ~ref).sum()), author_only=int((ref & ~ok).sum()),
                   above_1e_7=int((diff > 1.e-7).sum())))
    if a.ndim == 2:
        da, db = a[:, 1]-a[:, 0], b[:, 1]-b[:, 0]
        for tag, compare in (('pro', lambda t: t >= .05), ('against', lambda t: t <= -.05)):
            add(item, {tag+'_disagree': int((compare(da) != compare(db)).sum())})


def verify_geo(b, key, start, meta, signed, box):
    y, x = b['y'].astype(int), b['x'].astype(int)
    ids = (y-start)*1936+x
    require(np.array_equal(ids, signed['ids']), key+' ids')
    index = y-start-16, x
    with np.load(TMP / 'geo' / (key+'.npz')) as raw:
        require(np.isfinite(raw['s']).sum() == len(x), 'number of centres')
        for name in ('s', 't', 'p', 'g0', 'gt', 'gp', 'pick'):
            require(np.array_equal(b[name], raw[name][index], equal_nan=True), key+' '+name)
        for j, (name, code, role) in enumerate(zip('stp', '0tp', ['base', 'T', 'P'])):
            gs = signed['state'][:, j]
            require(np.bincount(gs, minlength=9).tolist() == meta['states'][role], 'manifest states')
            d = np.nan_to_num(b[name], nan=-1)
            require(np.array_equal(d, signed['d'][:, j]), key+' disparity')
            delta = raw['res'+code][index]
            differences(box['delta'], name, delta, signed['delta'][:, j])
            g = b['g'+code]
            diff = g != gs
            require(np.all(gs[diff] == 2) and np.all(g[diff] < 6), key+' state exceptions')
            aggregate(box['nearest_vs_closed'], name, dict(n=len(d), changed=int(diff.sum()),
                      scored=int((diff & b['score']).sum()), valid=int((d > 0).sum())))
            for i in np.flatnonzero(diff)[:1]:
                box['examples'].setdefault('edge_'+name,
                    [key, int(x[i]), int(y[i]), float(d[i]), int(g[i]), int(gs[i])])


def samples(b, key, pool, ev, valid, box):
    with np.load(TMP / 'patch' / f'{key}_{pool.upper()}.npz') as part:
        ids = b['y'].astype(int)*1936 + b['x']
        at = part['y'].astype(int)*1936 + part['x']
        idx = np.searchsorted(ids, at)
        require(np.array_equal(ids[idx], at) and len(np.unique(at)) == len(at), 'sample ids')
        for origin, check in (('s', 's'), (pool, 'h')):
            require(np.array_equal(b[origin][idx], part[check]), 'sample disparities')
        good = valid[idx]
        add(box['fixed'], {'sample': len(idx), 'double_image': int(good.sum())})
        for k, m in enumerate(MODES):
            for which in ([m, m+'_sym'] if m in 'FV' else [m]):
                differences(box['sample'], which, part[which][good], ev[idx[good], :, k])


def get_matched(key, pool, n):
    with np.load(TMP / 'matched' / f'{key}_{pool}.npz') as data:
        idx = data['idx']
        scores = {m: np.full((n, 2), np.nan) for m in MODES}
        why = {}
        for m, s in scores.items():
            s[idx] = data[m]
            why[m] = data[m+'_why']
        return idx, scores, why, data['g0'], data['g1'], data['c']


def switched(box, key, b, pool, new, old, tag):
    now = ballot(b, pool, new)[2]
    prev = ballot(b, pool, old)[2]
    for m in sorted(set(now) & set(prev) - {'S', 'oracleD', 'oracleZ'}):
        changed = now[m] != prev[m]
        ch = changed & b['score']
        aggregate(box[tag], pool+'/'+m, dict(n=int(changed.sum()), scored=int(ch.sum()),
                  gained=int((ch & now[m]).sum()), lost=int((ch & prev[m]).sum())))
        if m in ('H', 'F', 'HF') and ch.any():
            i = np.flatnonzero(ch)[0]
            row = {'key': key, 'x': int(b['x'][i]), 'y': int(b['y'][i]),
                   's': float(b['s'][i]), 'h': float(b[pool][i]),
                   'states': [int(b['g0'][i]), int(b['g'+pool][i])]}
            for mode, src in (('archive', new), ('independent', old)):
                row[mode] = [float(v) if np.isfinite(v) else None for v in src['F'][i]]
            box['examples'].setdefault(tag+'_'+pool+'_'+m, row)


def audit(full=True):
    locked = after_gate()
    box = {k: {} for k in ['delta', 'nearest_vs_closed', 'fixed', 'sample', 'first',
                            'matched', 'first_switch', 'matched_switch', 'examples']}
    for pair in PAIRS:
        for start in STARTS:
            key = f'{pair}_{start}'
            b = read(key)
            with np.load(RUN / (key+'.npz')) as f:
                signed = dict(f)
            meta = locked['blocks'][key]
            verify_geo(b, key, start, meta, signed, box)
            for j, pool in enumerate('tp'):
                ev = signed['evidence'][:, j]
                g0, g1 = signed['state'][:, 0], signed['state'][:, j+1]
                valid = (g0 >= 4) & (g1 >= 4)
                require(np.isnan(ev[~valid]).all() and np.isfinite(ev[valid, :, 5]).all(),
                        'observation flags')
                samples(b, key, pool, ev, valid, box)
                new = {m: ev[:, :, i] for i, m in enumerate(MODES)}
                orig = direct(key, pool, len(valid))
                for m in orig:
                    differences(box['first'], m, orig[m], new[m])
                switched(box, key, b, pool, new, orig, 'first_switch')
                if full:
                    idx, fresh, _, a, v, c = get_matched(key, pool, len(valid))
                    require(np.array_equal(g0, a) and np.array_equal(g1, v), key+' aligned geometry')
                    require(np.array_equal(idx, np.flatnonzero(valid)), 'matched ids')
                    differences(box['matched'], 'c', c.ravel(), ev[idx, :, 5].ravel())
                    for m in MODES:
                        differences(box['matched'], m, fresh[m], new[m])
                    switched(box, key, b, pool, new, fresh, 'matched_switch')
    return box


if __name__ == '__main__':
    full = '--first' not in sys.argv
    result = audit(full)
    save(TMP / ('compare.json' if full else 'early.json'), result)
    print(result['nearest_vs_closed'], result['fixed'])
    for key in ('first', 'sample', 'matched'):
        print(key, {m: (r['independent_only'], r['author_only'], r['max_abs'])
                    for m, r in result[key].items()})
    print('nonzero', {k: d for k, d in result['matched_switch'].items() if d['n']})
