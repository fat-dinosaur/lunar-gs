"""CPU-only check on the released table, optionally against a local R408 reconstruction."""
import json
import math
from pathlib import Path
import sys


def load(p):
    return json.loads(p.read_text('utf8'))


def check(r):
    text=Path(__file__).with_name('README.md').read_text('utf8')
    rows={x.split('|')[1]:x.split('|')[2:-1] for x in text.splitlines() if x.startswith('|')}
    assert r['identity']['checked']==236 and r['identity']['excluded']==12
    assert r['identity']['loss']==[196608,724608] and r['identity']['O']==[50836,47823]
    assert len(r['native'])==len(r['trajectory'])==11
    for j,data in r['native'].items():
        l,v= data['left'],data['right']
        line=rows[j]
        assert int(line[1])==v['common'] and line[4]==str(r['trajectory'][j]['first'].get('z1mm','无'))
        for i,x,eps in ((0,l['mean_mm'],.00005),(2,v['mean_mm'],.00005),(3,v['max_mm'],.0005)):
            assert abs(float(line[i])-x)<eps, j
        for eye,n in zip(('left','right'),(196608,724608)):
            f=data[eye]
            assert n==f['total']==sum(f[k] for k in ('common','only0','only1','empty'))
            assert math.isclose(f['mean_mm']*f['common'],f['sum_mm'])
            assert f['trim99']<=f['mean_mm']<=f['max_mm']
    q = r['native']['photo']['right']
    assert q['common']==504749 and math.isclose(q['mean_mm'],866.17132351)
    for key in ('min_alpha','max_z'):
        assert sum(row['common'] for row in r[key])==q['common']
        assert math.isclose(sum(row['sum_mm'] for row in r[key]),q['sum_mm'])
    for x,y in (('proxy','rest'),('initial','filled'),('same','other')):
        a,b = (r['shared'][key] for key in (x,y))
        assert a['n']+b['n']==q['common']
        assert math.isclose(a['mean']*a['n']+b['mean']*b['n'],q['sum_mm'])
    for key in ('mix','group','photo'):
        for v in r['ray'][key].values():
            assert v['full']['n']==v['n']
            assert v['id_error_mm']<.05
    for m in ('q10','all10','q_all','xyz_all','scale_all','alpha_all','peak_only'):
        for x in r['posthoc'][m]:
            assert x['change']['n']+x['change']['missing']==8192
    assert r['trajectory']['photo']['first']['any']==1
    assert r['trajectory']['photo']['first']['scale']==2
    print('11 methods, domains, partitions, conditional samples OK')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    table = load(Path(__file__).with_name('evidence.json'))
    check(table)
    if len(sys.argv)>1:
        candidate = load(Path(sys.argv[1])/'evidence.json')
        check(candidate)
        for d in (table,candidate):
            d['identity'].pop('seconds')
        assert table==candidate
        print('local table matches the release, excluding elapsed seconds')
