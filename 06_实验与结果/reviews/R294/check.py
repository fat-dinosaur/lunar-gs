"""R294 轻核查。默认仅读取库内轻量表和公开清单，--local 再对照本树重放结果。"""
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT/'local/r294'
PAIRS = ['A_30', 'A_270', 'B_30', 'B_270']
SPLIT = ['lower', 'band', 'other', 'unresolved']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def obj(path):
    return json.loads((HERE/path).read_bytes())


def tab(file, fields):
    out = {}
    with (HERE/file).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in fields.split())
            require(key not in out, key)
            out[key] = {k: (float(v) if 'sum_' in k else int(v))
                        for k, v in row.items() if v}
    return out


def audit():
    first, cmp = obj('frozen.json'), obj('compare.json')
    zones, trials = obj('zones/denominators.json'), obj('trial_check.json')
    receipts = obj('../../records/E058/predictions.json')['blocks']
    orig = HERE/'../../records/E058/trials.csv'
    require(hashlib.sha256(orig.read_bytes()).hexdigest() == trials['sha256'], 'trials')
    require(trials['fields']['rows'] == 1176 and not trials['mismatch_n'], 'trial verification')
    pop = tab('population.csv', 'pair zone')
    fill = tab('fill.csv', 'pair zone method domain')
    bins = tab('conflicts.csv', 'pair domain method')
    over = tab('overlap.csv', 'pair zone')
    lost = tab('excluded.csv', 'pair zone reason')
    reuse = tab('reuse.csv', 'pair zone method subset')
    require(not any(cmp['switches'].values()), 'switches')
    for key, value in cmp['fields'].items():
        require(not value['domain'] and not value['above_1e_8'], key)
    for p in PAIRS:
        mass = cmp['mass'][p]
        require(mass['computed'] == mass['original'] == receipts[p]['stats'], 'receipt')
        require(mass['band_mix_count'] == bins[p,'all','N']['front_events'], 'layer')
        for method, item in cmp['ray'][p].items():
            require(not item['count_diff'] and not item['different_non_tie'] and
                    item['max_abs_px'] < 1e-8, 'ray')
            row = bins[p,'all',method]
            require((row['events'],row['supplied']) == (item['events'],item['cells']), 'footprint')
        for i, zone in enumerate(SPLIT):
            r = pop[p,zone]
            require(zones[p[0]][p]['full']['missing_available_by_zone'][i][0] == r['holes'], zone)
            require(zones[p[0]][p]['roi']['missing_available_by_zone'][i][0] == r['hole_roi'], zone)
        slots = [f'{p}_{s}' for s in range(80, 1041, 192)]
        require(sum(cmp['missing'][key]['n'] for key in slots) == pop[p,'full']['holes'], p)
        for key in slots:
            row = cmp['missing'][key]
            require(row == dict(n=receipts[key]['missing'], **receipts[key]['on_missing']), key)
        for m in 'NWPZGU':
            n = sum(cmp['missing'][tag][m] for tag in slots)
            require(n == first['support'][p][m+'_missing'], 'initial supply')
    for (p, z), r in pop.items():
        require(r['N_outside'] + r['N_noq'] + r['N_q'] == r['N_full'], 'N mask')
        require(r['N_q'] == fill[p,z,'N','own']['provided'], 'Q')
        require(r['all6'] <= r['N_q'] <= r['any6'] <= r['hole_q'] <= r['hole_roi'] <= r['holes'], p)
        if p == 'sum':
            for col, value in r.items():
                require(value == sum(pop[k,z][col] for k in PAIRS), col)
        if z == 'full':
            for col, value in r.items():
                require(value == sum(pop[p,k][col] for k in SPLIT), col)
    for (p, z, m, scope), r in fill.items():
        den = pop[p,z]['all6' if scope == 'six' else 'hole_q']
        require(r['provided']+r['empty'] == den == r['holes'], 'denominator')
        require(r['hit50']+r['over1']+r['other_le1'] == r['provided'] >= r['onepx'], 'disjoint')
        if scope == 'own' and p == 'sum':
            for k, n in r.items():
                require(abs(n-sum(fill[a,z,m,scope][k] for a in PAIRS)) < 1e-8, k)
    for (p, z), r in over.items():
        a, b = [fill[p,z,k,'own'] for k in 'WN']
        require(r['W'] == a['provided'] and r['N'] == b['provided'], 'intersection')
        skip = [row for (k, v, _), row in lost.items() if p == k and z == v]
        require(r['W']-r['N'] == sum(row['n'] for row in skip), 'W extras')
        require(r['hit_W_on_shared'] + sum(row['hit50'] for row in skip) == a['hit50'], 'added')
        require(r['hit_N']+r['hit_gained_W']-r['hit_lost_W'] == r['hit_W_on_shared'], 'switch')
    for (p, z, m, subgroup), r in reuse.items():
        require(r['n'] == sum(r[f'band{i}'] for i in range(6)) and r['n'] >= r['distinct'], 'reuse')
        key = 'hit50' if subgroup == 'hit' else 'provided'
        require(r['n'] == fill[p,z,m,'own'][key], 'coverage')
    for m in ('N', 'W', 'P', 'G', 'U', 'Z'):
        a, b = [fill['sum',z,m,'own'] for z in ('lower','band')]
        # 给定真实支持在双 T 与任一 T/P 之间，按每条记录可任取时的保守界。
        low = a['hit50']/(a['holes'] + b['holes'] - b['hit50'])
        high = (a['hit50'] + b['hit50'])/(a['holes'] + b['hit50'])
        print(m, a['hit50'], '/', a['holes'], 'conditional label bounds %.6f%%..%.6f%%'
              % (100*low,100*high))
    print('public accounting OK')


def local():
    for name in ('conflicts.csv','details.json','examples.json','excluded.csv','fill.csv',
                 'overlap.csv','population.csv','repeat.csv','reuse.csv','trial_check.json'):
        require((HERE/name).read_bytes() == (LOCAL/'out'/name).read_bytes(), name)
    for name in ('compare.json','frozen.json','zones/denominators.json'):
        require(obj(name) == json.loads((LOCAL/name).read_bytes()), name)
    with (LOCAL/'ray/ray.json').open(encoding='utf8') as f:
        require(json.load(f) == obj('ray/ray.json'), 'ray replay')
    print('local replay OK')


if __name__ == '__main__':
    audit()
    if '--local' in sys.argv:
        local()
