"""纯人工验证，包含未通过的定量预报。无实拍或参考输入。"""
from pathlib import Path
import json
import sys
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import match74 as m
from fixtures import pair


def equal(a,b):
    np.testing.assert_array_equal(a,b)


def fixture(du,dv):
    left,right,true = pair(du,dv)
    p = m.photo_candidates(left,right)
    area = np.s_[10:86,160:496]
    n = true[area].size
    hit = (abs(p.candidates[...,1:4]-true[...,None]) <= 1.).any(2)
    raw = p.candidates[...,0]
    field = true*0+241  # 错误常量，独立于像素内容
    joint = m.with_field(p,field)
    equal(joint.candidates[...,:4],p.candidates)
    equal(joint.usable[...,:4],p.usable)
    equal(joint.candidates[...,4],field)
    supplied = np.broadcast_to([du,dv],(*true.shape,2))
    gradient = m.robust_slopes(true)
    np.testing.assert_allclose(gradient[area],supplied[area],atol=2.e-13,rtol=0)
    base = m.match(p,details=True)
    slope = m.match(p,supplied,details=True,block=701)
    assert base.counts['samples'] == slope.counts['samples']
    assert base.counts['lost'] == slope.counts['lost'] == 0
    if not du and not dv:
        equal(base.disparity,slope.disparity)
        equal(m.match(p, np.full_like(supplied,np.nan)),base.disparity)
    else:
        equal(slope.disparity,m.match(p,supplied,block=3072))
    wrong = m.match(joint,supplied)
    def summary(z):
        err = np.abs(z[area]-true[area])
        valid = np.isfinite(err)
        return dict(n=n,missing=int((~valid).sum()), within_1=int((err <= 1).sum()),
                    mae_px=float(err[valid].mean()) if valid.all() else None,
                    answered_mae_px=float(err[valid].mean()) if valid.any() else None)
    out = dict(du=du,dv=dv,absolute_hits=int(hit[area].sum()),
               recall=float(hit[area].mean()),raw=summary(raw),zero=summary(base.disparity),
               supplied=summary(slope.disparity),wrong_field=summary(wrong))
    # 逐标签暴力计算，与分块求积及并列次序独立。
    for y,x in [(31,160),(32,370),(63,470),(64,495)]:
        a = left[y-3:y+4,x-3:x+4].ravel()
        scores = np.full(304,-np.inf,dtype=np.float32)
        for d in range(64,min(368,x-2)):
            b = right[y-3:y+4,x-d-3:x-d+4].ravel()
            r = np.corrcoef(a,b)[0,1]
            if min(a.var(),b.var()) > 1.e-8 and r > 0:
                scores[d-64] = r
        peaks = []
        for i in np.argsort(-scores,kind='stable'):
            if not np.isfinite(scores[i]):
                break
            if i and scores[i] <= scores[i-1] or i < 303 and scores[i] < scores[i+1]:
                continue
            if all(abs(i+64-p0) >= 3 for p0 in peaks):
                peaks.append(i+64)
                if len(peaks) == 3:
                    break
        equal(p.candidates[y,x,1:], peaks + [np.nan]*(3-len(peaks)))
    return out


def edge_checks():
    y,x = np.indices((19,300))
    light = (x % 8)/8.
    d = np.where(x >= 80,80.,np.nan)
    p = m.photo_candidates(light,light,original=d)
    equal(p.candidates[9,230,1:], [64,72,80])
    r = m.match(p,details=True)
    assert r.disparity[9,230] == 80 and r.counts['lost'] == 0
    assert r.reason[9,81] == 2 and not p.usable[9,81,0]
    hole = np.ones(x.shape,bool)
    hole[9,156] = False
    t = m.photo_candidates(light,light,valid_right=hole,original=d)
    assert not t.usable[9,230,0] and p.usable[9,230,0]
    s = np.zeros((*x.shape,2))
    s[...,0] = -.75
    t0,t1 = m.match(t,details=True),m.match(t,s,details=True)
    assert t0.counts['slots'] == t1.counts['slots']
    assert t0.disparity[9,230] == t1.disparity[9,230] == 80
    s[:] = (np.nan, .1)
    bad = m.match(t,s,details=True)
    equal(t0.disparity,bad.disparity)
    assert bad.counts['bad_slopes'] == x.size
    s[:] = (.4,-.36)
    wide = m.match(t,s,details=True)
    equal(t0.disparity,wide.disparity)
    assert wide.counts['wide_slopes'] == x.size
    flat = m.photo_candidates(light*0,light*0,original=d)
    equal(m.match(flat),d)
    assert m.match(flat,details=True).reason[9,230] == 3
    z = m.field_disparity(np.array([[1.,0.,np.nan,-1.,2.]]),80.,np.array([[1,1,1,1,0]]))
    equal(z,[[80.,np.nan,np.nan,np.nan,np.nan]])
    try:
        m.match(t,s[...,0])
    except ValueError:
        pass
    else:
        raise AssertionError('bad shape accepted')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('需要开启断言')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    edge_checks()
    a,b = fixture(0.,0.),fixture(.12,-.08)
    gates = {'absolute_90': min(a['recall'],b['recall']) >= .90,
             'translation_same': a['zero'] == a['supplied'],
             'tilt_gain': all(b[k]['missing']==0 for k in ('zero','supplied')) and
                          b['supplied']['mae_px'] < b['zero']['mae_px']}
    result = dict(gates=gates,translation=a,plane=b)
    raw = json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)
    print(raw)
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open('x',encoding='utf8',newline='\n') as f:
            f.write(raw+'\n')
