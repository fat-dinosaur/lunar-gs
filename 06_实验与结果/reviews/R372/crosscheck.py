"""E075 同值槽和四查对照。只读已封存工件，输出轻量转移表。"""
from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import numpy as np

HOME = Path(__file__).resolve().parent


def read(path, keys):
    with np.load(path,allow_pickle=False) as f:
        return [f[k] for k in keys]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main(out,create):
    ref = HOME.parents[1]/'records/E075/predictions.json'
    assert digest(ref)==digest(out/'predictions.json')
    lock = json.loads(ref.read_text(encoding='utf8'))
    def load(tag,*keys):
        name = tag+'.npz'
        assert digest(out/name)==lock['files'][name]
        return read(out/name,keys)
    # admission 与搜索位置必须分离，按实测分逐元素核对；归零不得随开关改变。
    for name in ('trained','ordered','photo','zero'):
        s,delta = load(name+'_votes','samples','delta')
        fixed = load(name,'slopes','zeroed')
        for arm in ('admit','endpoints'):
            k = name+'_'+arm
            other,step = load(k+'_votes','samples','delta')
            for a,b in zip(fixed,load(k,'slopes','zeroed'),strict=True):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(s[...,:3],other[...,:3])
            if arm=='admit':
                np.testing.assert_array_equal(s,other)
                np.testing.assert_array_equal(delta,step)
            del other,step
        del s,delta
    d,v = load('common_bank','bank','usable')
    mask = v.any(-1)
    values = np.where(v,d,np.inf)
    unique = np.isfinite(values).sum(-1)
    for k in range(1,5):
        unique -= v[...,k] & np.any(values[...,:k]==values[...,k,None],axis=2)
    raw = np.isfinite(d[...,0])
    fixed = raw & ~v[...,0]
    summary = dict(usable=int(mask.sum()),one_slot=int((v.sum(-1)==1).sum()),
                   multiple=int((v.sum(-1)>1).sum()),multiple_values=int((unique>1).sum()),
                   has_duplicate=int((unique<v.sum(-1)).sum()),
                   no_raw_window=int((mask & fixed).sum()))
    a,b = [load(arm,'winner')[0] for arm in ('trained','flip')]
    rows = []
    for i in range(-1,5):
        for j in range(-1,5):
            sel = mask & (a==i) & (b==j)
            count = int(sel.sum())
            change = i>=0 and j>=0 and i!=j
            coincident = int((sel & (d[...,i]==d[...,j])).sum()) if change else 0
            rows.append(dict(trained=i,flip=j,n=count,swap=count if change else 0,
                             distinct=(count-coincident if change else 0),coincident=coincident))
    for key in ('n','swap','distinct','coincident'):
        assert sum(row[key] for row in rows)==lock['prediction_one'][key]
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    report = HOME/'slots.csv'
    if create:
        with report.open('x',encoding='utf8',newline='\n') as f:
            f.write(buf.getvalue())
    assert buf.getvalue().encode('utf8')==report.read_bytes()
    print(summary)


if __name__ == '__main__':
    if not __debug__ or len(sys.argv)<2 or sys.argv[2:] not in ([],['--create']):
        raise SystemExit('crosscheck.py RUN [--create]')
    main(Path(sys.argv[1]),len(sys.argv)==3)
