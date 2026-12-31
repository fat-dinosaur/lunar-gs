"""R370 synthetic-only experiment. No inputs. All real-data evaluation is out of scope."""
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import recenter76 as algo
from field import KEYS, Rig, read, validate

CASES = ('identity','plus','minus','tilt','bad_tilt','ripple','wrong','flat',
         'period4','alias8','shifted_flat','noise','edge','occluded','border')


def texture(name,x,y):
    if name=='flat':
        return np.full_like(x,.45)
    if name in ('period4','alias8'):
        period = 4 if name=='period4' else 8
        return .5+.32*np.cos((2*np.pi/period)*(x%period)+.31*y+.4*np.sin(.28*y))
    rng = np.random.Generator(np.random.PCG64(370))
    freq = rng.uniform(.25,1.85,17)
    phase = rng.uniform(-np.pi,np.pi,17)
    theta = rng.uniform(-1.2,1.2,17)
    out = np.zeros_like(x)
    for f,p,t in zip(freq,phase,theta):
        out += np.cos(f*(np.cos(t)*x+np.sin(t)*y)+p)
    return .5+.42*np.tanh(.19*out)


def plane(name,k):
    if name in ('tilt','bad_tilt'):
        return lambda x,y: 18.+.07*(x-k.cx)-.035*(y-k.cy)
    if name=='ripple':
        return lambda x,y: 18.+1.25*np.sin(np.pi*x/24)
    if name=='edge':
        return lambda x,y: np.where(x>=98,19.,13.)
    return lambda x,y: np.full(x.shape,dict(alias8=24.,restart=64.).get(name,18.))


def photos(name,k):
    """Trace fronto-parallel, ripple or slanted graphs from each camera independently."""
    y,x = np.mgrid[:k.height,:k.width]
    a,b = np.zeros_like(x,float), np.zeros_like(x,float)
    real = plane(name,k)
    for u in (-1/3,0.,1/3):
        for v in (-1/3,0.,1/3):
            xx, yy = x+u,y+v
            if name in ('tilt','bad_tilt'):
                inv = (xx+18-.07*k.cx-.035*(yy-k.cy))/.93
            elif name=='edge':
                inv = np.where(xx>=98-19,xx+19,xx+13)
            elif name=='ripple':
                inv = xx+18
                for _ in range(20):
                    inv = xx+real(inv,yy)
            else:
                inv = xx+real(xx,yy)
            assert np.max(abs(inv-real(inv,yy)-xx))<1.e-10
            a += texture(name,xx,yy)/9
            b += texture(name,inv+(2 if name=='shifted_flat' else 0),yy)/9
    b = .81*b+.09
    if name=='noise':
        gen = np.random.Generator(np.random.PCG64(370))
        a,b = [np.clip(z+gen.normal(0.,.02,z.shape),0.,1.) for z in (a,b)]
    vl,vr = np.ones_like(a,bool),np.ones_like(a,bool)
    if name=='border':
        vl[28:41,90:97] = False
        vr[58:66,65:69] = False
    return a,b,vl,vr


def initial(k,uv,d,slope,sd,gray,scale):
    """Construct the prior field from independently specified camera coordinates."""
    n = len(d)
    xyz = k.inverse(uv,d)
    basis = np.zeros((n,3,3))
    basis[:,0,0], basis[:,1,1] = xyz[:,2]/k.fx, xyz[:,2]/k.fy
    basis[:,:,2] = -xyz/d[:,None]
    xy = np.diag([2.4,2.])*scale[:,None,None]
    orient = np.zeros_like(basis)
    orient[:,:2,:2] = xy
    orient[:,2,:2] = np.asarray(slope) @ xy
    orient[:,2,2] = sd
    rot,axes,_ = np.linalg.svd(basis @ orient)
    rot[:,:,2] *= np.linalg.det(rot)[:,None]
    ids = 5+2*np.arange(n,dtype='i8')
    state = dict(xyz=xyz, scale=axes, quat=Rotation.from_matrix(rot).as_quat()[:,[3,0,1,2]],
                 alpha=np.full(n,.94), gray=gray, id=ids, parent=ids-1, born=np.full(n,8,dtype='i8'))
    validate(state)
    return state


def fixture(name):
    if name=='restart':
        k = Rig(192,96,480.,460.,95.5,47.5,.6)
        uv = np.array([[100.,30.],[125.,58.],[150.,47.]])
    else:
        k = Rig(192,96,240.,216.,95.5,47.5,.36)
        y,x = np.mgrid[18:79:12,38:147:12]
        uv = np.column_stack([x.ravel(),y.ravel()]).astype(float)
    a,b,vl,vr = photos(name,k)
    if name=='border':
        uv[0,0], uv[1,0] = -2.,14.
    truth = plane(name,k)(*uv.T)
    n = len(truth)
    prior = np.full(n,dict(identity=18.,plus=16.,minus=19.,wrong=11.,period4=17.,
                           alias8=15.,ripple=18.,shifted_flat=18.,noise=17.,restart=63.).get(name,16.))
    slope = (0.,0.)
    if name in ('tilt','bad_tilt'):
        prior = truth-.75
        slope = (.07,-.035) if name=='tilt' else (-.18,.12)
    if name=='edge':
        prior = truth-1.
    size = np.ones(n)
    if name=='occluded':
        dup = np.arange(0,n,11)
        uv = np.vstack([uv,uv[dup]])
        truth = np.r_[truth, np.full(len(dup),15.)]
        prior = np.r_[prior, np.full(len(dup),14.)]
        size = np.r_[size,np.full(len(dup),.4)]
    gray = a[uv[:,1].astype(int),uv[:,0].astype(int).clip(0,k.width-1)]
    field = initial(k,uv,prior,slope,.95 if name=='noise' else .2,gray,size)
    return k,field,a,b,vl,vr,truth,n


def assess(k,obj,truth,n,views,images,masks):
    q,_ = algo.project(k,obj)
    err = abs(q[:,2]-truth)
    dz = obj['xyz'][:,2]-k.fx*k.base/truth
    out = dict(n=len(err),d_mae=float(err.mean()),d_max=float(err.max()),
               z_mm=1000*float(abs(dz).mean()),gt1_px=int((err>1+1.e-10).sum()))
    diff = np.diff(dz[:n].reshape(6,10),axis=1)
    out.update(edges=diff.size,edge_mm=1000*float(abs(diff).mean()))
    for key,v,a,m in zip(('left','right'),views,images,masks,strict=True):
        out[key+'_mse'] = float(np.mean((v['image'][m]-a[m])**2))
        out[key+'_covered'] = int(((v['alpha']>=.5)&m).sum())
    return out,err


def export_check(k,src,result,temp):
    p = temp/'field.npz'
    with p.open('xb') as f:
        np.savez(f,**result.state)
    loaded = read(p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    p.unlink()
    for key in KEYS:
        np.testing.assert_array_equal(loaded[key],result.state[key])
        if key in KEYS[3:]:
            np.testing.assert_array_equal(loaded[key],src[key])
    q,c = algo.project(k,src)
    r,z = algo.project(k,loaded)
    np.testing.assert_allclose(q[:,:2],r[:,:2],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(q[:,2]+result.delta_px,r[:,2],atol=1.e-10,rtol=0)
    drift = np.linalg.norm(c-z,axis=(1,2))/np.linalg.norm(c,axis=(1,2))
    assert drift.max()<1e-8
    np.linalg.cholesky(z)
    for old,new in zip(result.after,algo.views(k,loaded),strict=True):
        for key in old:
            np.testing.assert_array_equal(old[key],new[key])
    return loaded, digest, float(drift.max())


def run_case(name, temp):
    k,src,a,b,l,r,truth,n = fixture(name)
    results = {}
    original,old_err = assess(k,src,truth,n,algo.views(k,src),(a,b),(l,r))
    rows = [dict(scene=name,mode='keep',**original,move=0,worse=0,better=0)]
    for mode in algo.MODES:
        t0 = time.perf_counter()
        u = algo.relocate(k,src,a,b,valid_left=l,valid_right=r,mode=mode)
        elapsed = time.perf_counter()-t0
        results[mode] = u
        loaded,signature,drift = export_check(k,src,u,temp)
        metrics,err = assess(k,loaded,truth,n,u.after,(a,b),(l,r))
        why,counts = np.unique(u.reason,return_counts=True)
        assert sum(counts)==len(err) and 'pending' not in why
        assert (u.delta_px!=0).sum()==(u.reason=='move').sum()
        assert u.counters['pairs']==3264*u.counters['evaluated']
        rows.append(dict(scene=name,mode=mode,**metrics,
                         move=int((u.delta_px!=0).sum()),worse=int((err>old_err+1e-10).sum()),
                         better=int((err+1e-10<old_err).sum()),**u.counters,drift=drift,
                         seconds=round(elapsed,6),sha256=signature,
                         reasons=' '.join(f'{w}={c}' for w,c in zip(why,counts))))
    main = results['volume']
    for u in results.values():
        np.testing.assert_array_equal(np.isfinite(u.fit_scores),np.isfinite(main.fit_scores))
    image = results['image']
    report = dict(same_image_delta=bool(np.array_equal(main.delta_px,image.delta_px)),
                  same_image_reason=bool(np.array_equal(main.reason,image.reason)),
                  different_thin=int((main.delta_px!=results['thin'].delta_px).sum()),
                  different_sheet=int((main.delta_px!=results['sheet'].delta_px).sum()))
    if name in ('plus','minus'):
        report['integer_goal'] = bool(rows[1]['move']>=n/2 and rows[1]['d_mae']<=.5*original['d_mae'])
    if name=='identity':
        report['identity'] = bool(not main.delta_px.any())
    if name=='plus':
        # Alter held rows only. Admission can change, proposals must not.
        distorted = b.copy()
        distorted[np.arange(k.height)%4>=2] = .5
        held = algo.relocate(k,src,a,distorted)
        np.testing.assert_array_equal(main.proposed_px,held.proposed_px)
        np.testing.assert_array_equal(main.fit_scores,held.fit_scores)
        report['held_flat_moved'] = int((held.delta_px!=0).sum())
    return rows,report


def run():
    table = []
    reports = {}
    with TemporaryDirectory(dir=HERE) as tmp:
        for scene in CASES:
            rows,result = run_case(scene,Path(tmp))
            table.extend(rows)
            reports[scene] = result
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(table[1]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    return out.getvalue(),reports


if __name__=='__main__':
    if sys.argv[1:] not in ([],['--save']):
        raise SystemExit('experiment.py [--save]')
    table,summary = run()
    if sys.argv[1:]:
        with (HERE/'trials.csv').open('x',encoding='utf8',newline='') as f:
            f.write(table)
        with (HERE/'results.json').open('x',encoding='utf8',newline='\n') as f:
            json.dump(summary,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
    else:
        old = list(csv.DictReader((HERE/'trials.csv').read_text().splitlines()))
        new = list(csv.DictReader(table.splitlines()))
        for row in old+new:
            row.pop('seconds')
        assert old==new and json.loads((HERE/'results.json').read_text())==summary
        print('exact replay excluding timings',len(old))
