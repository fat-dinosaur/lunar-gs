"""R367 只生成既定人工数据。固定开关，同一候选、同一分母。"""
from pathlib import Path
import csv
import json
import sys
import hashlib
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]/'05_算法代码/ellipsoid_gs'
sys.path[:0] = [str(CODE),str(HERE.parent/'R358')]
import fixtures
import match74 as old
import patch75 as api

METHODS = ('zero','photo','analytic')
MODES = api.POLICIES
NAMES = 'broad fine repeat tilt reverse exposure aperture ripple response step oblique thin'.split()


def mae(err, valid):
    return float(err[valid].mean()) if valid.any() else None


def equal(a,b):
    np.testing.assert_array_equal(a,b)


def same_as_legacy(a,b):
    for k in ('winner','reason','disparity','zeroed'):
        equal(getattr(a,k),getattr(b,k))
    assert a.counts == b.counts


def check_442(p,t,log):
    """442 个已知点上撤去 backup，不改变实际算法。这里没有原双目答。"""
    y,x = np.mgrid[10:86:6,160:359:6].reshape(2,-1)
    assert not np.isfinite(p.candidates[y,x,0]).any()
    assert int(p.usable[y,x].sum()) == 1299
    votes = log['eligible'][y,x]
    scores = np.where(votes,log['score'][y,x],-np.inf)
    disp = log['estimate'][y,x]
    accepted = votes.any(1)
    err = abs(disp[np.arange(len(y)),scores.argmax(1)]-t[y,x])
    near = (votes & (abs(disp-t[y,x,None]) <= 1)).any(1)
    return dict(n=len(y),near=int(near.sum()),missing=int((~accepted).sum()),
                bad=int((accepted & (err > 1)).sum()),mae_px=mae(err,accepted))


def rows(p, t, result, log, strict, domain, area):
    d = p.candidates[...,0]
    valid = np.isfinite(result.disparity)
    raw = np.isfinite(d)
    old_ok = abs(d-t) <= 1.
    e = abs(result.disparity-t)
    fail = ~(e <= 1.)
    strict_ok = abs(strict.disparity-t) <= 1.
    sampled = abs(p.candidates-t[...,None]) <= 1.
    emitted = abs(log['estimate']-t[...,None]) <= 1.
    near = (sampled & p.usable).any(2)
    eligible = (emitted & log['eligible']).any(2)
    competes = (emitted & log['competes']).any(2)
    for which,mask in [('all',area),('raw',area & raw),('gap',area & ~raw)]:
        def count(flag):
            return int(np.count_nonzero(mask & flag))
        def slots(flag):
            return int(np.count_nonzero(mask[...,None] & flag))
        n = int(mask.sum())
        yield dict(domain=domain,part=which,n=n,original_ok=count(old_ok),raw_near=count(sampled.any(2)),
                   usable_near=count(near),eligible_near=count(eligible),competing_near=count(competes),
                   dropped=count(near & ~eligible),dropped_fail=count(near & ~eligible & fail),
                   lost_vote=count(eligible & fail),answer=int(count(valid)),missing=count(~valid),
                   bad=count(valid & fail),fail=count(fail),fallback=count(result.winner<0),
                   accepted=count(result.winner>=0),filled=count(~raw & valid),
                   raw_to_bad=count(old_ok & fail),raw_fixed=count(raw & ~old_ok & ~fail),
                   damaged=count(strict_ok & fail),corrected=count(~strict_ok & ~fail),
                   zeroed=count(result.zeroed),mae_answered=mae(e,valid & mask),
                   loss304=mae(np.where(valid,e,304.),mask),
                   cap1=mae(np.where(valid,np.minimum(e,1.),1.),mask),
                   slots=slots(p.usable),taps=196*slots(p.usable),
                   proposed=slots(log['eligible']),competes=slots(log['competes']),
                   penalized=slots(log['penalized']),entered=slots(log['entered']),left=slots(log['left']),
                   entered_competes=slots(log['entered'] & log['competes']),
                   left_competes=slots(log['left'] & log['competes']),
                   switches=slots(log['updated']))


def evaluate(name, left, right, truth, slopes, replay):
    p = old.photo_candidates(left,right)
    y,x = np.indices(left.shape)
    area = (y>=10)&(y<len(left)-10)&(x>=160)&(x<496)
    assert area.sum() == (25536 if name.startswith('old_') else 14784)
    assert np.isfinite(truth).all()
    # 以下匹配只接收 p 和指定的斜率。真值不传入实现。
    for label,field in zip(METHODS,[None,old.robust_slopes(p.candidates[...,0]),slopes],strict=True):
        for mode in MODES:
            log = {}
            result = api.match(p,field,policy=mode,audit=log,details=True)
            equal(np.isfinite(log['samples']).all(-1),p.usable)
            if mode=='strict':
                strict = result
                same_as_legacy(strict,old.match(p,field,details=True))
                probes = log['samples'][...,:3].copy()
                shifts = log['delta'].copy()
            else:
                equal(probes,log['samples'][...,:3])
                if mode=='admit':
                    equal(shifts,log['delta'])
                    equal(strict.disparity.shape,result.disparity.shape)
            assert result.counts['slots'] == strict.counts['slots']
            assert result.counts['samples'] == int(p.usable.sum())*196
            assert result.counts['lost'] == 0
            if name=='old_plane' and label=='analytic':
                replay[mode] = check_442(p,truth,log)
            for domain,mask in [('fixed',area),('canvas',np.ones_like(area))]:
                for r in rows(p,truth,result,log,strict,domain,mask):
                    yield dict(scene=name,slopes=label,policy=mode,**r)
    print(name,'checked',flush=True)


def decide(records):
    at = {(r['scene'],r['slopes'],r['policy']):r for r in records
          if r['domain']=='fixed' and r['part']=='all'}
    def two(name,s):
        return at[name,s,'strict'],at[name,s,'endpoints']
    f,g = two('old_flat','zero')
    a,b = two('old_plane','analytic')
    tests = dict(old_flat=g['damaged']==0 and g['loss304']-f['loss304'] <= .01,
                 old_plane=2*b['fail'] <= a['fail'], same_strict_and_budget=True,
                 no_missing_increase=all(v['missing'] <= at[name,s,'strict']['missing']
                     for (name,s,k),v in at.items() if k=='endpoints'))
    result = {}
    for s in METHODS:
        pooled = {}
        for k in MODES:
            got = [at[n,s,k] for n in NAMES]
            agg = {j:sum(r[j] for r in got) for j in ('n','fail','bad','missing','usable_near',
                   'eligible_near','dropped','dropped_fail','lost_vote','raw_to_bad','raw_fixed',
                   'damaged','corrected','taps','entered','left','entered_competes','left_competes')}
            for j in ('loss304','cap1'):
                agg[j] = sum(r[j]*r['n'] for r in got)/agg['n']
            pooled[k] = agg
        new,base = pooled['endpoints'],pooled['strict']
        for key in ('fail','loss304','raw_to_bad'):
            tests[s+'_'+key] = new[key] <= base[key]
        violations = []
        for n in NAMES:
            a,b = two(n,s)
            if (200*(b['fail']-a['fail']) > a['n'] or b['cap1']-a['cap1'] > .02):
                violations.append(n)
        tests[s+'_per_scene'] = not violations
        result[s] = dict(pooled=pooled,violations=violations)
    return dict(gates=tests,allow_default=all(tests.values()),new=result)


def main(dest):
    from independent.scenes import scenes
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    dest.mkdir(parents=True,exist_ok=False)
    replay,table = {},[]
    for name,du,dv in [('old_flat',0.,0.),('old_plane',.12,-.08)]:
        l,r,t = fixtures.pair(du,dv)
        table.extend(evaluate(name,l,r,t,np.broadcast_to([du,dv],(*l.shape,2)),replay))
    for expected,case in zip(NAMES,scenes(),strict=True):
        assert expected == case[0]
        table.extend(evaluate(*case,replay))
    assert len(table)==14*3*3*6
    with (dest/'trials.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    meta = decide(table)
    meta.update(replay442=replay,opencv=cv2.__version__,numpy=np.__version__)
    paths=[CODE/'patch75.py',CODE/'match74.py',HERE.parent/'R358/fixtures.py',
           HERE/'independent/scenes.py',HERE/'independent/DESIGN.md',
           HERE/'PLAN.md',HERE/'API.md',HERE/'evaluate.py',dest/'trials.csv']
    meta['sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (dest/'summary.json').write_text(json.dumps(meta,indent=2,sort_keys=True,allow_nan=False)+'\n',
                                     encoding='utf8',newline='\n')
    print(meta['gates'],flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('请开启断言')
    main(Path(sys.argv[1]))
