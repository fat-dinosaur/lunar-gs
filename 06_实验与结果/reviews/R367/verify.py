"""仅凭 R367 轻量表核对分母、罚区、门槛和保原，不读照片。"""
import csv
import json
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]/'05_算法代码/ellipsoid_gs'


def main(folder):
    summary = json.loads((folder/'summary.json').read_text(encoding='utf8'))
    for path in [HERE/'PLAN.md', HERE/'API.md', HERE/'evaluate.py', CODE/'patch75.py',
                 CODE/'match74.py', HERE.parent/'R358/fixtures.py', HERE/'independent/scenes.py',
                 HERE/'independent/DESIGN.md',folder/'trials.csv']:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == summary['sha256'][path.name]
    data = {}
    with (folder/'trials.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(name) for name in ('scene','slopes','policy','domain','part'))
            assert key not in data
            data[key] = {k:float(v) if v else None for k,v in row.items()}
    assert len(data) == 756
    metrics = ('mae_answered','cap1','loss304')
    groups = {k[:4] for k in data}
    for group in groups:
        scene,slope,mode,domain = group
        a,x,y = [data[*group,k] for k in ('all','raw','gap')]
        base = data[scene,slope,'strict',domain,'all']
        assert a['n'] == (25536 if scene.startswith('old_') else 14784) if domain=='fixed' else (
            a['n'] == 512*(96 if scene.startswith('old_') else 64))
        assert x['missing'] == 0 and y['answer'] == a['filled']
        assert x['n'] == data[scene,slope,'strict',domain,'raw']['n']
        for k in ('n','slots','taps','raw_near','usable_near','original_ok','zeroed'):
            assert a[k] == base[k]
        for k in a:
            if k in metrics:
                w = 'answer' if k=='mae_answered' else 'n'
                assert abs((a[k] or 0)*a[w]-(x[k] or 0)*x[w]-(y[k] or 0)*y[w]) < 1.e-6
            else:
                assert a[k] == x[k]+y[k]
        for r in (a,x,y):
            assert r['answer']+r['missing'] == r['fallback']+r['accepted'] == r['n']
            assert r['bad']+r['missing'] == r['fail']
            assert r['taps'] == r['slots']*196
            assert r['dropped_fail'] <= r['dropped'] <= r['usable_near'] <= r['raw_near']
            assert r['entered'] <= r['penalized'] <= r['proposed']
            assert r['entered_competes'] <= r['entered'] and r['left_competes'] <= r['left']
            assert r['entered']+r['left'] <= r['proposed'] <= r['slots']
        assert a['fail'] == base['fail']+a['damaged']-a['corrected']
    new = {k[0] for k in data if not k[0].startswith('old_')}
    assert len(new)==12
    for s in ('analytic','photo','zero'):
        both = {}
        for mode in ('strict','admit','endpoints'):
            rows = [data[name,s,mode,'fixed','all'] for name in sorted(new)]
            combined = summary['new'][s]['pooled'][mode]
            for k,v in combined.items():
                total = sum(r[k] for r in rows)
                expected = total/12 if k in metrics else total
                assert abs(v-expected) < 1.e-10
            both[mode] = combined
        for k in ('fail','raw_to_bad','loss304'):
            assert summary['gates'][s+'_'+k] == (both['endpoints'][k] <= both['strict'][k])
        bad = []
        for name in new:
            f = data[name,s,'strict','fixed','all']
            g = data[name,s,'endpoints','fixed','all']
            if g['fail']-f['fail'] >= 74 or g['cap1'] > f['cap1']+.02:
                bad.append(name)
        assert sorted(bad) == sorted(summary['new'][s]['violations'])
        assert summary['gates'][s+'_per_scene'] == (not bad)
    assert summary['allow_default'] == all(summary['gates'].values())
    print('verified 756 rows, 252 groups, 12 new conditions')


if __name__ == '__main__':
    import sys
    if not __debug__:
        raise SystemExit('开启断言')
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'tables')
