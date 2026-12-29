"""独立计票器。先用 direct 全量计算，第二阶段才可注入锁定的五种纹理分数。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from locked import PAIRS, STARTS, TMP, require, gate, save, digest
from source import FB, OUT, read


def direct(key, pool, n):
    with np.load(TMP / 'direct' / f'{key}_{pool}.npz') as f:
        res = {}
        for mode in ('D', 'F', 'X'):
            a = np.full((n, 2), np.nan)
            a[f['idx']] = f[mode]
            res[mode] = a
        return res


def ballot(base, pool, scores):
    """评分标签和无参考决策分开。原始缺测保留，未换解默认为原值。"""
    d, h, g, k = (base[name] for name in ('s', pool, 'g0', 'g'+pool))
    has = np.isfinite(h)
    require(np.array_equal(has, k > 0), 'candidate support')
    both = (g >= 4) & (k >= 4)
    geo = (g >= 7) & (k >= 7)
    geosel = (g == 8) & (k == 7)
    margin = {m: s[:, 1]-s[:, 0] for m, s in scores.items()}
    valid = {m: both & np.isfinite(v) for m, v in margin.items()}
    common = geo & np.logical_and.reduce(list(valid.values()))
    support = {'has': has, 'inside': both, 'geo': geo, 'common': common}
    support.update({'ok'+m: geo & ok for m, ok in valid.items()})
    acts = {'S': np.zeros_like(has), 'G': geosel,
            'H': geosel & valid['F'] & (margin['F'] > -.05),
            'HD': geosel & valid['D'] & (margin['D'] > -.05),
            'HF': geosel & valid['F'] & (margin['F'] >= .05)}
    for m, ok in valid.items():
        acts['T0'+m] = ok & (margin[m] >= .05)
        acts[m] = geo & acts['T0'+m]
    # 两种标签都用初始读数作端点，存档 S 深度固定旧分层。
    ref, refd = base['zr'], base['dr']
    do, dn = abs(d-refd), abs(h-refd)
    e = abs(base['old']-ref)
    e1 = abs((FB/h if pool == 't' else base['photo'])-ref)
    e1 = np.where(has, e1, e)
    dn = np.where(has, dn, do)
    big = abs(base['saved']-ref) > 1
    fine, mid = ~big & (do <= 1), ~big & (do > 1)
    acts.update({'oracleZ': has & (e1 < e), 'oracleD': has & (dn < do)})
    require(all(not np.any(a & ~has) for a in acts.values()), 'switch absent')
    good, fix, bad = has & (e < .05), has & (e > 1) & (e1 < .05), has & (e > .05) & (e1 > .05)
    groups = {'all': np.ones_like(has), 'has': has, 'good': good, 'fix': fix, 'bad': bad,
              'rest': has & ~(good | fix | bad), 'hurt': good & (e1 > .05),
              'hurt1': good & (e1 > 1), 'big': big, 'fine': fine, 'mid': mid,
              'big_has': big & has, 'fine_has': fine & has, 'mid_has': mid & has,
              'recover': (e > 1) & (e1 <= 1), 'wrong': has & (e1 > e),
              'wide': base['block'] > 0}
    return groups, support, acts, margin, (e, e1, do, dn)


def metrics(take, sel, errors, fine):
    e, en, d, dn = errors
    ze = np.where(sel, en, e)
    de = np.where(sel, dn, d)
    return dict(n=int(take.sum()), changed=int((take & sel).sum()),
                gross=int((take & (ze > 1)).sum()),
                new=int((take & (ze > 1) & (e <= 1)).sum()),
                saved=int((take & (ze <= 1) & (e > 1)).sum()),
                sum_m=float(ze[take].sum()), sum_d=float(de[take].sum()),
                n_fine=int((take & fine).sum()), fine_m=float(ze[take & fine].sum()),
                over_px=int((take & (de > 1)).sum()))


def add(acc, row):
    for k, v in row.items():
        acc[k] = acc.get(k, 0) + v
    return acc


def aggregate(table, key, values):
    add(table.setdefault(key, {}), values)


def vetoes(base, pool, take, sup, acts, margin):
    """有备选者的互斥退出阶梯，先几何再图像。附两解状态联合分布。"""
    g, k = base['g0'], base['g'+pool]
    geom, gs = sup['geo'], acts['G']
    yes, ok = take & sup['has'], sup['okF']
    bins = {'old_only': (g < 7) & (k >= 7), 'new_only': (g >= 7) & (k < 7),
            'both_fail': (g < 7) & (k < 7), 'no_G': geom & ~gs,
            'F_miss': gs & ~ok, 'F_veto': gs & ok & (margin['F'] <= -.05),
            'H': acts['H']}
    counts = {name: int((yes & mask).sum()) for name, mask in bins.items()}
    require(sum(counts.values()) == yes.sum(), 'veto partition')
    mat = np.bincount(10*g[yes]+k[yes], minlength=89)
    return counts, {f'{i:02}': int(v) for i, v in enumerate(mat) if v}


def tally(provider, onblock=None):
    stats, rates, drops, cells, inventory = {}, {}, {}, {}, {}
    for pair in PAIRS:
        for start in STARTS:
            key = f'{pair}_{start}'
            b = read(key)
            q = b['score']
            for pool in 'tp':
                scores = provider(key, pool, len(q))
                info = ballot(b, pool, scores)
                groups, sup, acts, margin, err = info
                pre = f'{pair}/{pool}'
                for method, sel in acts.items():
                    aggregate(stats, f'{pre}/{method}', metrics(q, sel, err, groups['fine']))
                for name, mask in groups.items():
                    take = q & mask
                    vals = {'n': int(take.sum())}
                    for k, sel in {**sup, **acts}.items():
                        vals[k if k != 'has' else 'available'] = int((take & sel).sum())
                        if k in acts:
                            vals['same_'+k] = int((take & sup['common'] & sel).sum())
                    aggregate(rates, f'{pre}/{name}', vals)
                    if name == 'wide' and take.any():
                        rates[f'{pre}/wide_{start}'] = vals
                    if name in ('all', 'fix', 'hurt', 'recover', 'big'):
                        counts, matrix = vetoes(b, pool, take, sup, acts, margin)
                        aggregate(drops, f'{pre}/{name}', counts)
                        aggregate(cells, f'{pre}/{name}', matrix)
                before = {'n': len(q), 'q': int(q.sum()), 'big_disagree': int(
                    (q & (groups['big'] != (err[0] > 1))).sum())}
                for k in ('g0', 'g'+pool):
                    for i, v in enumerate(np.bincount(b[k], minlength=9)):
                        before[k+'_'+str(i)] = int(v)
                inventory[key+'/'+pool] = before
                if onblock is not None:
                    onblock(b, pair, start, pool, scores, info)
    return dict(stats=stats, rates=rates, drops=drops, states=cells, inventory=inventory)


def merged(table, pool, row, pairs=PAIRS):
    a = {}
    for pair in pairs:
        add(a, table[f'{pair}/{pool}/{row}'])
    return a


def primary(ledger):
    acc = {}
    for pool in 'tp':
        s = {m: merged(ledger['stats'], pool, m) for m in
             ('S', 'G', 'H', 'HD', 'HF', 'D', 'F', 'X', 'T0D', 'T0F', 'oracleZ', 'oracleD')}
        fine = []
        station = []
        pairs = []
        for pair in PAIRS:
            r, h = [ledger['stats'][f'{pair}/{pool}/{m}'] for m in ('S', 'H')]
            fine.append(1000*(h['fine_m']-r['fine_m'])/r['n_fine'])
            pairs.append(h['gross']-r['gross'])
        for j in (0, 2):
            station.append(sum(pairs[j:j+2]))
        fix = merged(ledger['rates'], pool, 'fix')
        rules = [10*s['H']['gross'] <= 9*s['S']['gross'], s['H']['sum_m'] < s['S']['sum_m'],
                 sum(fine)/4 <= .1, max(station) <= 0,
                 (4*fix['H'] >= fix['n']) if fix['n'] else None]
        acc[pool] = dict(methods=s, H_rules=rules, fine_change_mm=fine,
                         gross_delta_pairs=pairs, gross_delta_stations=station,
                         fix={k: fix[k] for k in ['n', 'inside', 'geo', 'G', 'H', 'HD', 'HF']},
                         losses=merged(ledger['drops'], pool, 'fix'),
                         protective_losses=merged(ledger['drops'], pool, 'hurt'))
    return acc


if __name__ == '__main__':
    gate()
    ledger = tally(direct)
    save(TMP / 'first.json', ledger)
    result = primary(ledger)
    result['commitments'] = {folder.name: {p.stem: digest(p) for p in sorted(folder.glob('*.npz'))}
                             for folder in (OUT, TMP / 'direct')}
    result['coverage'] = __import__('json').loads((TMP / 'coverage.json').read_bytes())
    save(TMP / 'independent.json', result)
    for p in 'tp':
        print(p, result[p]['H_rules'], result[p]['fix'], result[p]['losses'])
