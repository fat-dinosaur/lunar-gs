"""锁后审计。默认只复核已存人工场，--replay 在本目录临时重跑并比字节。"""
import csv
import contextlib
import io
import json
import sys
import tempfile
import numpy as np
from artificial import CAM, HERE, cases, render, field, make, ANCHOR, H, tag
from run import sha, lock, score
import propose78 as m


def witness():
    scene = make([ANCHOR])
    y = render(CAM,make([ANCHOR,tag(H,a=.16,c=1)]),.2)
    weak = render(CAM,make([ANCHOR,tag(H,a=.15,c=1)]),.2)
    diff = float(np.max(abs(y-weak)))
    a,first,_ = m.edit(CAM,y,scene,method='joint')
    b,secure,_ = m.edit(CAM,y,scene)
    print('post-hoc weak rival',diff,first.action,secure.action,secure.reason,secure.unresolved)
    assert diff < .01 and first.action=='birth' and secure.reason=='unexcluded'
    assert len(a['xyz'])==2 and len(b['xyz'])==1


def verify(root):
    digest = json.loads((HERE/'lock.json').read_text(encoding='utf8'))['sha256']
    assert digest==sha(root/'predictions.npz')
    with (HERE/'tables/trials.csv').open(encoding='utf8',newline='') as f:
        items = {(r['name'],r['method']):r for r in csv.DictReader(f)}
    assert len(items)==196
    boundary,identical,delta,photos = [],0,0.,0.
    for i,(name,obs,initial,ident,truth) in enumerate(cases()):
        folder = root/f'{i:02d}'
        actual = {}
        for mode in m.METHODS:
            r = items[name,mode]
            assert sha(folder/'before.npz')==r['input_sha256']
            file = folder/(mode+'.npz')
            assert sha(file)==r['output_sha256']
            a = field.read(file)
            pred = render(CAM,a,.2)
            assert abs(np.sum((pred-obs)**2)-float(r['after_sse'])) < 1.e-10
            if mode in ('guard','screen'):
                actual[mode] = a,pred
            updated = r['action'] in ('birth','replace')
            if updated:
                idx = -1
                assert a['alpha'][idx] > .15 and a['parent'][idx]==(-1 if ident is None else ident)
                assert a['id'][idx] > initial['id'].max()
            else:
                for k in initial:
                    np.testing.assert_array_equal(initial[k],a[k])
                idx = None if ident is None else int(np.flatnonzero(a['id']==ident)[0])
            ok = not updated if truth is None else False
            if truth is not None and idx is not None:
                x,y,z = a['xyz'][idx].astype(float)
                u = CAM.fx*(x/z)+CAM.cx
                v = CAM.fy*(y/z)+CAM.cy
                d = CAM.fx*CAM.base/z
                e = max(abs(d-truth[2]),np.hypot(u-truth[0],v-truth[1]))
                ok = e<=1
                if abs(e-1)<=1.e-5:
                    boundary.append((name,mode,float(e)))
            assert ok==bool(int(r['success'])),(name,mode)
        g,pg = actual['guard']
        s,ps = actual['screen']
        for k in ('xyz','scale','quat','id','parent','born'):
            np.testing.assert_array_equal(g[k],s[k])
        identical += int(np.array_equal(g['alpha'],s['alpha']) and np.array_equal(g['gray'],s['gray']))
        delta = max(delta,float(abs(g['alpha']-s['alpha']).max()))
        photos = max(photos,float(abs(pg-ps).max()))
    print('verified 196 cases. Identical appearance, max alpha and recomposition differences:',
          identical,delta,photos)
    print('within 1e-5 of 1 px:',boundary)


def repeat():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = HERE/tmp/'replay'
        output = HERE/tmp/'report'
        with contextlib.redirect_stdout(io.StringIO()):
            lock(root)
            score(root,output)
        for f in ('summary.json','trials.csv','stages.csv'):
            assert (HERE/'tables'/f).read_bytes()==(output/f).read_bytes(),f
        verify(root)
        print('byte-identical replay')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('开启断言')
    witness()
    if sys.argv[1:]==['--replay']:
        repeat()
    else:
        verify(HERE/'artifacts' if len(sys.argv)==1 else HERE/sys.argv[1])
