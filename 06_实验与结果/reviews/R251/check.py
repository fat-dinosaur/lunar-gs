"""Public consistency checks for the R251 aggregate tables. Standard library only."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / 'records'
PAIRS = [f'{s}_{a}' for s in 'ABC' for a in (30, 270)]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def table(name):
    with (HERE / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check():
    for k, v in json.loads((HERE / 'lock.json').read_text('utf-8')).items():
        path = (REC if '/' in k else HERE) / k
        need(hashlib.sha256(path.read_bytes()).hexdigest() == v, k)
    coverage = table('coverage.csv')
    need(sum(int(r['q']) for r in coverage) == 1768892 and
         sum(int(r['n']) for r in coverage) == 1420202, 'coverage')
    ledger = {(r['pair'], r['layer']): r for r in table('metrics.csv')}
    profiles = {(r['pair'], r['group']): r for r in table('groups.csv')}
    detail = table('support.csv')
    bound = table('bounds.csv')
    quantities = ('s_mm', 'p_mm', 'best_mm', 'gain_mm', 'damage_mm', 'new_delta_mm')
    for pair in PAIRS+['pooled']:
        row, fine = ledger[pair, 'all'], ledger[pair, 'fine']
        rows = [r for r in detail if r['pair'] == pair]

        def total(name):
            return sum(float(r[name]) for r in rows)

        for category in ('n', 'new', 'both', 'rescued'):
            need(total(category) == int(row[category]), 'support count')
        need(total('fine') == int(fine['n']) and total('fine_new') == int(fine['new']),
             'fine support count')
        for col, agg in [('gain_mm', 'fine_gain_mm'), ('damage_mm', 'fine_damage_mm'),
                         ('new_delta_mm', 'fine_new_delta_mm')]:
            need(abs(total(agg)/total('fine')-float(fine[col])) < 1e-7, agg)
        for name in ('rescued', 'new', 'both', 'fine', 'fine_new'):
            ref = profiles.get((pair, name))
            count = int(ref['n']) if ref else 0
            need(count == total(name), name)
            if not count:
                continue
            for hull in ('none', 'single_side', 'boundary', 'around'):
                need(sum(int(r[name]) for r in rows if r['hull'] == hull) == int(ref[hull]), hull)
            for rad in (0, 4, 12, 36, 108, 324, 972):
                need(sum(int(r[name]) for r in rows if int(r['r_px']) == rad) == int(ref['r'+str(rad)]),
                     'radius')
            for k in ('gt08', 'anchor', 'protect', 'border'):
                need(total(name+'_'+k) == int(ref[k]), k)
        for col in row.keys()-{'pair', 'layer'}-set(quantities):
            need(int(row[col]) == sum(int(ledger[pair, layer][col]) for layer in ('fine', 'mid', 'gross')),
                 'layer counts')
        for layer in ('all', 'fine', 'mid', 'gross'):
            m = ledger[pair, layer]
            need(int(m['s_gross']) == int(m['rescued'])+int(m['both'])
                 and int(m['p_gross']) == int(m['new'])+int(m['both'])
                 and int(m['n']) == sum(int(m[k]) for k in ('rescued', 'new', 'both', 'neither'))
                 and int(m['best20']) == int(m['s20'])+int(m['gain20'])
                 and int(m['s20']) == int(m['loss20'])+int(m['keep20'])
                 and int(m['p20']) == int(m['gain20'])+int(m['keep20']), 'transition')
            need(abs(float(m['s_mm'])-float(m['gain_mm'])-float(m['best_mm'])) < 1e-7 and
                 abs(float(m['p_mm'])-float(m['damage_mm'])-float(m['best_mm'])) < 1e-7,
                 'oracle')
    for layer in ('all', 'fine', 'mid', 'gross'):
        m = ledger['pooled', layer]
        rows = [ledger[k, layer] for k in PAIRS]
        for col in m.keys()-{'pair', 'layer'}-set(quantities):
            need(sum(int(r[col]) for r in rows) == int(m[col]), 'pooled count')
        for col in quantities:
            value = sum(int(r['n'])*float(r[col]) for r in rows)/int(m['n'])
            need(abs(value-float(m[col])) < 1e-7, 'pooled mm')
        print(layer, {k: round(mean(float(r[k]) for r in rows), 6) for k in quantities})
    for r in bound:
        pair, group = r['pair'], r['group']
        need(0 <= float(r['forced_damage_mm']) <= float(r['actual_damage_mm']), 'bound')
        if '_around_' not in group:
            ref = profiles[pair, group]
            need(int(r['n']) == int(ref['n']) and int(r['fit']) == int(ref['n']) -
                 int(ref['protect']) - int(ref['fallback']), 'bound support')
        if group == 'fine_new':
            t = ledger[pair, 'fine']
            need(int(r['fit']) == int(r['n']) and
                 abs(float(r['actual_damage_mm'])/int(t['n'])-float(t['new_delta_mm'])) < 1e-7,
                 'bound units')
        if group.endswith('_around_108'):
            ref = next(t for t in detail if t['pair'] == pair and t['hull'] == 'around'
                       and t['r_px'] == '108')
            need(int(ref['fine_worse']) == int(r['n']) == int(r['fit'])
                 and abs(float(r['actual_damage_mm'])-float(ref['fine_damage_mm'])) < 1e-5,
                 'around 108')


if __name__ == '__main__':
    check()
