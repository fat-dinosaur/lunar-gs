"""只用随附汇总与标准库检查分母、联表和计票。不读取影像或参考。"""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = ['A_30', 'A_270', 'B_30', 'B_270']


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def rows(name):
    with (HERE / (name+'.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def keyed(name, keys, floats=()):
    data = {}
    for row in rows(name):
        k = tuple(row.pop(field) for field in keys)
        require(k not in data, name+' duplicate')
        data[k] = {label: (float(x) if label in floats else int(x)) for label, x in row.items()}
    return data


def check():
    meta = json.loads((HERE/'checks.json').read_bytes())
    rates = keyed('rates', ('pool', 'pair', 'group'))
    gates = keyed('gates', ('pool', 'group'))
    states = keyed('states', ('pool', 'group', 'old', 'new'))
    quality = keyed('quality', ('pool', 'group', 'step'))
    loss = keyed('loss', ('pool', 'stratum', 'method'), ('fine_m', 'sum_m', 'sum_d'))
    for name, t in meta['score_checks'].items():
        require(t['rows'] == 144 and not t['mismatches'] and
                sum(t['fields'].values()) == 144*187, name)
    flips = rows('flips')
    for key, report in meta['comparison']['first_switch'].items():
        changes = [r for r in flips if r['pool']+'/'+r['method'] == key]
        require(len(changes) == report['n'] and sum(int(r['rated']) for r in changes)
                == report['scored'], 'flip count')
    require(not any(d['n'] for d in meta['comparison']['matched_switch'].values()), 'matched')
    for (p, label, group), r in rates.items():
        if label == 'sum':
            for k, v in r.items():
                require(v == sum(rates[p, a, group][k] for a in PAIRS), (p, group, k))
        require(r['all_five'] <= r['geo'] <= r['centres'] <= r['alt'] <= r['n'], group)
        require(r['H'] <= r['G'] <= r['geo'] and r['new_or_image'] <=
                r['either_or_image'] <= r['alt'], group)
        require(r['either_or_image'] <= r['new_or_image']+r['old_ok']-r['geo'], group)
        require(r['either_or_image'] >= max(r['new_or_image'], r['new_ok']+r['old_ok']-r['geo']), group)
        for mode in 'DFVIX':
            require(r['shared_'+mode] <= r['all_five'] <= r['own_'+mode] <= r['both_'+mode], mode)
    for (p, layer), c in gates.items():
        r = rates[p, 'sum', layer]
        require(sum(c.values()) == r['alt'] and c['H'] == r['H'], 'gates')
        cells = Counter()
        for (pool, k, x, y), d in states.items():
            if pool == p and k == layer:
                cells['alt'] += d['n']
                for tag, test in [('geo', min(x, y) >= '7'), ('old_ok', x >= '7'),
                                  ('new_ok', y >= '7'), ('G', x == '8' and y == '7'),
                                  ('centres', min(x, y) >= '4')]:
                    cells[tag] += d['n'] * test
        require(all(r[k] == cells[k] for k in ('alt', 'geo', 'old_ok', 'new_ok', 'G', 'centres')), 'states')
        require(c['old_only'] == r['new_ok']-r['geo'] and
                c['new_only'] == r['old_ok']-r['geo'], 'single rejection')
    for (p, layer, stage), t in quality.items():
        r = rates[p, 'sum', layer]
        require(t['n'] == r[stage] == sum(t[k] for k in
                ('F_ok', 'cap', 'footprint', 'low_source', 'low_partner', 'low_both')), 'quality')
        if stage == 'geo':
            require(t['all_five'] == r['all_five'], 'common')
            for m in 'DFVIX':
                require(t['n'] - t['lost_'+m] == r['own_'+m], 'quality_'+m)
    for (p, label, m), t in loss.items():
        s = loss[p, label, 'S']
        require(t['n'] == s['n'] and t['gross'] == s['gross']+t['new']-t['saved'], m)
    for p in 'tp':
        r = {group: row for (pool, pair, group), row in rates.items() if pool == p and pair == 'sum'}
        fix, hurt, rec = r['fix'], r['hurt'], r['recover']
        s, h = loss[p, 'sum', 'S'], loss[p, 'sum', 'H']
        require(s['n'] == r['all']['n'] == 811896 and s['gross'] == 45704, 'support')
        require(rec['n'] == loss[p, 'sum', 'oracleZ']['saved'], 'oracle')
        require(r['has']['n'] == sum(r[k]['n'] for k in ('fix', 'good', 'bad', 'rest')), 'partition')
        fine_delta = sum((loss[p, a, 'H']['fine_m']-loss[p, a, 'S']['fine_m'])*1000 /
                         loss[p, a, 'S']['n_fine'] for a in PAIRS)/4
        main = [10*h['gross'] <= 9*s['gross'], h['sum_m'] < s['sum_m'], fine_delta <= .1,
                all(loss[p, a, 'H']['gross'] <= loss[p, a, 'S']['gross'] for a in 'AB'),
                4*fix['H'] >= fix['n']]
        require(main == meta['H'][p]['H_rules'], 'H')
        require(4*fix['either_or_image'] < fix['n'] and 10*rec['geo'] < s['gross'], 'ceiling')
        if fix['all_five'] and hurt['all_five']:
            g = 100*fix['shared_G'] >= 85*fix['all_five'] and (
                hurt['shared_G'] < min(hurt['shared_D'], hurt['shared_F']))
            f = (100*(fix['shared_F']-fix['shared_D']) >= 5*fix['all_five'] and
                 hurt['shared_F'] <= hurt['shared_D'])
        else:
            g, f = None, None
        print(p.upper(), 'H', main, 'G', g, 'F-D', f if p == 't' else 'n/a',
              'ceiling', fix['either_or_image'], '/', fix['n'], 'required', (fix['n']+3)//4,
              'fine delta mm', fine_delta)
    print('public arithmetic OK')


if __name__ == '__main__':
    check()
