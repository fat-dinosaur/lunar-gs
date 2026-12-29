"""R279 事后拆分。所有表以预测冻结后的同址分类生成，绝不将标签用于预测。"""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from locked import PAIRS, STARTS, HERE, TMP, load, require, save, digest
from source import FB, K, pose, read
from direct import plane, compensated, corr
from matched import image, sqrt_filter
from compare import after_gate, get_matched, MODES, SCORE_SHA
from account import aggregate, ballot, direct, merged, vetoes

DEST = TMP / 'out'


def finite(v):
    return float(v) if np.isfinite(v) else None


def csv_out(name, rows):
    with (DEST / (name+'.csv')).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def group_rates(group, s, a, m, g, k):
    values = {'n': group, 'alt': s['has'], 'centres': s['inside'],
              'old_ok': (g >= 7) & s['has'], 'new_ok': k >= 7,
              'new_agree': k == 7, 'geo': s['geo'], 'all_five': s['common']}
    available = np.logical_or.reduce([np.isfinite(m[mode]) for mode in MODES])
    values['any_image'] = available
    values['new_or_image'] = (k >= 7) | available
    values['either_or_image'] = values['old_ok'] | values['new_or_image']
    for mode in MODES:
        values['both_'+mode] = np.isfinite(m[mode])
        values['own_'+mode] = s['ok'+mode]
    for mode in ('G', 'H', 'HD', 'HF', 'T0D', *MODES):
        values[mode] = a[mode]
        values['shared_'+mode] = s['common'] & a[mode]
    for mode in ('F', 'V'):
        values['gain_'+mode] = s['common'] & (m[mode] > m['D'])
        values['flip_'+mode] = s['common'] & (m['D'] <= 0) & (m[mode] > 0)
    return {name: int((group & val).sum()) for name, val in values.items()}


def why_codes(why):
    # 两个解一起归因，顺序为补偿上限、任一图不完整、低标准差。
    flags = why[:, 0] | why[:, 1]
    codes = np.select([flags == 0, (flags & 4) > 0, (flags & 3) > 0,
                       flags == 8, flags == 16, flags == 24],
                      [0, 1, 2, 3, 4, 5], default=-1)
    require(not (codes < 0).any(), 'reason')
    return codes


def split_quality(parent, idx, why, s, m):
    code = why_codes(why['F'])
    masks = {'n': parent, 'geo': parent & s['geo']}
    # 保留各纹理缺失的重叠，以及只有一个缺项的情形。
    missing = sum((~np.isfinite(m[t])).astype(int) for t in MODES)
    masks['all_five'] = parent & (missing == 0)
    for t in MODES:
        masks['lost_'+t] = parent & ~np.isfinite(m[t])
        masks['only_'+t] = masks['lost_'+t] & (missing == 1)
    result = {k: int(v.sum()) for k, v in masks.items()}
    for i, key in enumerate(('F_ok', 'cap', 'footprint', 'low_source', 'low_partner', 'low_both')):
        result[key] = int((parent[idx] & (code == i)).sum())
    require(not np.any(parent & ~s['inside']), 'quality outside')
    require(result['F_ok'] == result['n'] - result['lost_F'], 'F reason')
    return result


def direction_control(key, pair, b, pool, matrix, images, scores, acts, flips):
    """只在首次与匹配 H 决定相反的位置做单因素复检。无监督选点。"""
    before = direct(key, pool, len(b['x']))
    initial = ballot(b, pool, before)[2]
    h_before = initial['H']
    for m in ('D', 'F', 'X', 'T0D', 'T0F', 'T0X', 'G', 'H', 'HD', 'HF'):
        for i in np.flatnonzero(initial[m] != acts[m]):
            mode = 'F' if m in ('G', 'H', 'HF') else m[-1]
            v, w = before[mode][i], scores[mode][i]
            flips.append(dict(key=key, pool=pool, x=int(b['x'][i]), y=int(b['y'][i]), method=m,
                              rated=int(b['score'][i]), first=int(initial[m][i]), matched=int(acts[m][i]),
                              first_margin=finite(v[1]-v[0]), matched_margin=finite(w[1]-w[0])))
    at = np.where(acts['H'] != h_before)[0]
    out = []
    if not len(at):
        return out
    hyp = [[plane(mat, b['x'][at], b['y'][at], b[d][at]) for mat in (np.eye(3, 4), matrix)]
           for d in ('s', pool)]
    c = .49 / np.minimum.reduce([f[2] for r in hyp for f in r])
    scores_control = {}
    for name, kernel in (('axis32', compensated), ('symmetric32', sqrt_filter)):
        values = []
        for r, t in hyp:
            u, bad = kernel(images[0], r, c)
            v, bad2 = kernel(images[1], t, c)
            values.append(corr(u, v, bad | bad2)[0])
        scores_control[name] = np.array(values).T
    for j, i in enumerate(at):
        row = {'pair': pair, 'pool': pool, 'x': int(b['x'][i]), 'y': int(b['y'][i]),
               'g0': int(b['g0'][i]), 'g1': int(b['g'+pool][i]),
               'rated': bool(b['score'][i])}
        for name, f in [('axis64', before['F'][i]), ('symmetric_match', scores['F'][i]),
                        *[(n, v[j]) for n, v in scores_control.items()]]:
            row[name] = dict(F=list(map(finite, f)), margin=finite(f[1]-f[0]),
                             accept=bool(f[1]-f[0] > -.05))
        out.append(row)
    return out


def decompose():
    rates, cascades, cells, quality, off, cases, control = {}, {}, {}, {}, {}, {}, []
    flips = []
    for pair in PAIRS:
        st = ('B' if pair[0] == 'A' else 'A') + pair[1:]
        imgs = image(pair), image(st)
        mat = pose(pair)
        proj = K @ np.column_stack((mat[:3, :3] @ np.linalg.inv(K), mat[:3, 3] / FB))
        for start in STARTS:
            key = f'{pair}_{start}'
            first = read(key)
            q = first['score']
            roi = (400 <= first['x']) & (first['x'] < 1904)
            for pool in 'tp':
                idx, scores, why, g, k, _ = get_matched(key, pool, len(q))
                b = dict(first, g0=g)
                b['g'+pool] = k
                tags, s, a, m, err = ballot(b, pool, scores)
                control.extend(direction_control(key, pair, first, pool, proj, imgs, scores, a, flips))
                for name, tag in {'rated': q, 'roi_no_q': roi & ~q, 'outside_roi': ~roi}.items():
                    aggregate(off, pool+'/'+name, {f: int((tag & cond).sum()) for f, cond in
                              [('n', tag), ('alt', s['has']), ('geo', s['geo']), ('G', a['G']), ('H', a['H'])]})
                for layer in ('all', 'fix', 'hurt', 'recover', 'big', 'wrong', 'wide', 'good',
                              'bad', 'rest', 'fine', 'mid', 'has'):
                    take = q & tags[layer]
                    row = group_rates(take, s, a, m, g, k)
                    for label in (pair, 'sum'):
                        aggregate(rates, (pool, label, layer), row)
                    if layer == 'wide' and row['n']:
                        rates[(pool, key, 'blob')] = row
                    if layer in ('all', 'fix', 'hurt', 'recover', 'big', 'wide'):
                        cuts, grid = vetoes(b, pool, take, s, a, m)
                        aggregate(cascades, (pool, layer), cuts)
                        aggregate(cells, (pool, layer), grid)
                    if layer in ('all', 'fix', 'hurt', 'recover'):
                        for stage, test in [('centres', s['inside']), ('geo', s['geo']), ('G', a['G'])]:
                            aggregate(quality, (pool, layer, stage), split_quality(take & test, idx, why, s, m))
                # 只保留必要坐标和状态、分数，参考仅给分类。
                witness = {
                    'fix_old_rejected_new_agree': tags['fix'] & (g < 7) & (k == 7),
                    'fix_two_occluded': tags['fix'] & (g == 6) & (k == 6),
                    'fix_geo': tags['fix'] & s['geo'], 'hurt_G': tags['hurt'] & a['G'],
                    'hurt_H': tags['hurt'] & a['H'], 'recover_G': tags['recover'] & a['G'],
                    'G_missing_F': a['G'] & ~s['okF']}
                for kind, use in witness.items():
                    for i in np.flatnonzero(q & use)[:3 if kind == 'recover_G' else 1]:
                        v = dict(pair=pair, x=int(b['x'][i]), y=int(b['y'][i]), g0=int(g[i]),
                                 g1=int(k[i]), D=finite(m['D'][i]), F=finite(m['F'][i]),
                                 G=bool(a['G'][i]), H=bool(a['H'][i]))
                        name = pool+'/'+kind
                        if kind == 'recover_G':
                            cases.setdefault(name, []).append(v)
                        else:
                            cases.setdefault(name, v)
    output = []
    for (pool, pair, name), r in sorted(rates.items()):
        output.append(dict(pool=pool, pair=pair, group=name, **r))
    csv_out('rates', output)
    csv_out('flips', flips)
    csv_out('gates', [dict(pool=k, group=g, **r) for (k, g), r in sorted(cascades.items())])
    csv_out('states', [dict(pool=k, group=g, old=pair[0], new=pair[1], n=n)
                       for (k, g), values in sorted(cells.items()) for pair, n in sorted(values.items())])
    csv_out('quality', [dict(pool=k, group=g, step=step, **r)
                        for (k, g, step), r in sorted(quality.items())])
    return dict(off=off, examples=cases, direction=control)


def export():
    after_gate()
    DEST.mkdir(exist_ok=True)
    ledger = load(TMP / 'recalculated.json')
    rep = load(TMP / 'audit.json')
    meta = decompose()
    meta['score_input_sha256'] = SCORE_SHA
    meta['score_checks'] = {key: {k: v for k, v in obj.items() if k != 'primary'}
                            for key, obj in rep.items()}
    meta['comparison'] = load(TMP / 'compare.json')
    meta['H'] = {p: {k: v for k, v in rep['recalculated']['primary'][p].items()
                     if k in ('fine_change_mm', 'H_rules', 'gross_delta_pairs', 'gross_delta_stations')}
                 for p in 'tp'}
    meta['base_checks'] = {dir: sum(digest(TMP / dir / (key+'.npz')) != expected
                                   for key, expected in table.items())
                           for dir, table in load(HERE/'independent.json')['commitments'].items()}
    save(DEST / 'checks.json', meta)
    rows = []
    for p in 'tp':
        for key, pairs in [(k, [k]) for k in PAIRS] + [('A', PAIRS[:2]), ('B', PAIRS[2:]),
                           ('30', PAIRS[::2]), ('270', PAIRS[1::2]), ('sum', PAIRS)]:
            for m in ('S', 'G', 'H', 'HD', 'HF', 'T0D', *MODES, 'oracleZ', 'oracleD'):
                a = merged(ledger['stats'], p, m, pairs)
                rows.append(dict(pool=p, stratum=key, method=m, **a))
    csv_out('loss', rows)
    print('output', [f.name for f in sorted(DEST.iterdir())], 'first hash mismatches', meta['base_checks'])
    print('orientation controls', meta['direction'])
    if '--check' in sys.argv:
        for stem in ('flips.csv', 'rates.csv', 'gates.csv', 'states.csv', 'quality.csv', 'loss.csv', 'checks.json'):
            require((DEST/stem).read_bytes() == (HERE/stem).read_bytes(), 'replay mismatch '+stem)
        print('seven evidence files byte-identical')


if __name__ == '__main__':
    export()
