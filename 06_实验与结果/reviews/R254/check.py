"""Public aggregate identities only. No reference data or external dependencies."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def need(test, why):
    if not test:
        raise ValueError(why)


def read(name):
    return json.loads((HERE/name).read_text('utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, *keys):
    with (HERE/name).open(encoding='utf-8') as f:
        data = list(csv.DictReader(f))
    rows = {tuple(r[k] for k in keys): {k: float(v) if k.endswith('_mm') else int(v)
                                       for k, v in r.items() if k not in keys} for r in data}
    need(len(data) == len(rows), 'duplicate group')
    for key, row in rows.items():
        if key[0] != 'pooled':
            continue
        parts = [r for k, r in rows.items() if k[0] != 'pooled' and k[1:] == key[1:]]
        for col, value in row.items():
            if col.endswith('_mm'):
                need(abs(sum(r[col]*r['n'] for r in parts)/row['n']-value) <= 1e-9, col)
            else:
                need(sum(r[col] for r in parts) == value, col)
    return rows


def check():
    for name, sig in (read('freeze.json')['code_and_inputs'] | read('lock.json')).items():
        need(sha((ROOT if '/' in name else HERE)/name) == sig, 'hash '+name)
    extra, small = read('extra.json'), read('small.json')
    need(sha(HERE/'extra.py') == extra['script_sha256'], 'extra code')
    need(sha(HERE/'extra.json') == read('extra.lock.json')['extra.json'], 'extra table')
    slopes = table('slope.csv', 'pair', 'group')
    right = table('right.csv', 'pair', 'candidate', 'anchors', 'group')
    for (pair, group), r in slopes.items():
        for tag in ('s', 'p', 'f', 'legal'):
            need(r[tag+'_gross'] == r['s_gross']-r[tag+'_rescue']+r[tag+'_new'], 'S transition')
        need(r['f_gross'] == r['p_gross']-r['f_fix_p']+r['f_break_p'], 'P transition')
        need(r['illegal'] == 0 and r['f_mm'] == r['legal_mm'], 'legality')
        for cand in ('S', 'P'):
            for anchors in ('projected', 'reverse'):
                b = right[pair, cand, anchors, group]
                need(b['n'] == r['n'] and
                     sum(b[x+'_gross'] for x in ('agree', 'near', 'far', 'missing'))
                     == r[cand.lower()+'_gross'], 'same events')
    for (pair, cand, source, group), b in right.items():
        need(b['outside'] == b['invalid'] == 0 and b['covered']+b['hole'] == b['n']
             and b['hole'] == b['missing'] and b['near']+b['far']+b['agree'] == b['covered']
             and b['same'] == b['agree_self'], 'projection')
        if group != 'all':
            continue
        gross, accurate = (right[pair, cand, source, g] for g in ('own_gross', 'own_accurate'))
        for name in ('agree', 'near', 'far', 'missing'):
            need(gross[name] == b[name+'_gross'] and accurate[name] == b[name+'_accurate'],
                 'accuracy strata')
        if pair != 'pooled':
            continue
        print(cand, source, 'gross n / covered / conflict / accurate rejected',
              gross['n'], gross['covered'], gross['near']+gross['far'],
              accurate['near']+accurate['far'])
        for sign in ('near', 'far'):
            if source == 'projected':
                c = extra['projected'][cand+'_'+sign]
                need(c['n'] == b[sign] and c['target_accurate'] == b[sign+'_accurate'] and
                     c['both_accurate'] <= min(c['target_accurate'], c['source_accurate']),
                     'owner check')
            print(sign, 'gross among flags (%)', round(100*gross[sign]/b[sign], 3))
    for g in ('all', 'fine'):
        print(g, 'six-pair S / P / F (mm)',
              *(round(mean(r[c] for (pair, k), r in slopes.items()
                           if pair != 'pooled' and k == g), 6) for c in ('s_mm', 'p_mm', 'f_mm')))
    for k in ('uses', 'unique'):
        a = small[k]
        need(a['total'] == a['scored']+a['no_q_inside_strip']+a['outside_strip'], 'coverage')
        for col in ('sgbm', 'subpixel'):
            need(sum(a[col][c] for c in ('fine', 'mid', 'gross_near', 'gross_far'))
                 == a['scored'], 'anchor classes')
        b = extra['small'][k]
        need(a['subpixel']['gross_near'] == b['lamp']['n'] ==
             b['right_support']+b['right_conflict']+b['right_hole'], 'near anchors')
    m = small['window_px']
    need(abs(sum(m[k]['mean'] for k in ('local_error', 'structure', 'absent'))
             -m['overall']['mean']) < 2e-9, 'window sums')
    print('R254 public aggregate checks passed')


if __name__ == '__main__':
    check()
