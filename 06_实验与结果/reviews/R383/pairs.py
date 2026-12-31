"""Post-seal, read-only E077 prediction contrasts. No geometry references."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'05_算法代码/ellipsoid_gs'))
from train77_core import FAMILIES, c, need, load, sha, arrays, equal
from train76 import frame_diff
import numpy as np


def table(root):
    lock = c.REC/'E077/predictions.json'
    need(sha(root/'predictions.json')==sha(lock),'seal')
    p = load(lock)
    def get(file):
        path = root/file
        need(sha(path)==p['files'][file],'digest')
        return arrays(path)
    def pair(x,y,step):
        pre = step=='init'
        field = lambda a: get(a+'/'+step+'.npz')
        native = lambda a: get('ready/'+a+'.npz' if pre else a+'/end.npz')
        a,b = field(x),field(y)
        c.same_ids(a,b)
        m,n = native(x),native(y)
        rendered = []
        for suffix in ('_view','_right'):
            d = frame_diff(*(get(k+'/'+step+suffix+'.npz') for k in (x,y)))
            rendered.append([d['both'],d['before_only'],d['after_only'],d['above_0_1_mm'],
                             d['z_mm']['mean'],d['z_mm']['max']])
        return dict(field=equal(a,b),native=equal(m,n),eyes=rendered,
                    rows={k:int((m[k]!=n[k]).any(1).sum()) for k in c.PARAMS})
    def loss(a):
        old = get('cpu/'+a+'/visibility.npz')['before']
        active = get('cpu/'+a+'/decision.npz')['delta']!=0
        post = get(a+'/init_visibility.npz')['reload']
        return c.visible(old)&~active&~c.visible(post)
    details = {}
    for family in FAMILIES:
        stable,joint = (family+'_'+key for key in ('stable','joint'))
        x,y = loss(stable),loss(joint)
        details[family] = dict(comparison=pair(stable,joint,'init'),
                               lost_common=int((x&y).sum()),lost_only_stable=int((x&~y).sum()),
                               lost_only_joint=int((~x&y).sum()))
    history = []
    for b,order in enumerate(p['orders']):
        def tag(role):
            return f'b{b}_'+p['mapping'][role]
        comparisons = dict(keep=pair(tag('keepA'),tag('keepB'),'final'))
        for family in FAMILIES:
            a,both = tag(family+'_stable'),tag(family+'_joint')
            comparisons[family] = pair(a,both,'final')
        history.append(comparisons)
    return dict(seal=sha(lock),initial=details,blocks=history,
                columns=['common','only_first','only_second','change_gt_0.1mm','mean_abs_mm','max_abs_mm'])


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('pairs.py RUN')
    print(json.dumps(table(Path(sys.argv[1])),indent=1,allow_nan=False))
