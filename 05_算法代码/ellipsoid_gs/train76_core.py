"""E076. Photo-only CPU stages and sealed, non-overwriting artifacts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[key] = '1'

import numpy as np
import scipy
from field import Rig, KEYS, read, validate, covariance
import recenter76 as rc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = ROOT/'06_实验与结果'
HOME = EX/'reviews/R374'
REC = EX/'records'
CPU = ('keep','volume','window','plane','thin','sheet','image')
ARMS = (*CPU, 'repeat')
PARAMS = ('p','q','s','a','c')
LINE = ('id','parent','born')
SHAPE = (385,1281)
N = 13580
SEED = 62
LOCKS = {'base.npz':'adaptive/final.npz','base_view.npz':'adaptive/final_view.npz',
         'base_right.npz':'adaptive/final_right.npz','camera.json':'settings.json'}


def need(test, msg):
    if not test:
        raise ValueError(msg)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def write(p,obj):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,allow_nan=False,sort_keys=True,ensure_ascii=False,indent=1)
        f.write('\n')


def arrays(p):
    with np.load(p,allow_pickle=False) as data:
        return dict(data)


def pack(path, **values):
    with path.open('xb') as f:
        np.savez(f,**values)


def files(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def inputs():
    src = load(REC/'E073/predictions.json')
    prior = src['config']['code']
    programs = ['field.py','train.py','train_core.py','../stereo_gs/render41.py',
                '../stereo_gs/lock49.py','../terrain_splat/src/terrain_splat/dual.py',
                '../official_probe/evidence.json']
    original = {(HERE/f).resolve().relative_to(ROOT).as_posix():sha(HERE/f) for f in programs}
    need(all(h==prior[k] for k,h in original.items()),'E073 code drift')
    need(sha(HERE/'recenter76.py')=='b8613b0ac46a7fcff0b013b6054a97cbd45569cbec65d011462b7242fa3e6542',
         'R370 drift')
    paths = [HERE/f for f in ('train76.py','train76_core.py','verify76.py','recenter76.py')]
    paths += [HERE.parent/'terrain_splat/src/terrain_splat'/s for s in
              ('__init__.py','consensus.py','surfel.py','tangent.py')]
    paths += [EX/'protocols/E076.json',EX/'protocols/E076_完整场重定位.md',
              REC/'E073/predictions.json',REC/'E073/starts.json',HOME/'PLAN.md']
    original.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(code=original,source={k:src['files']['zer/'+v] for k,v in LOCKS.items()},
                photo=load(REC/'E073/starts.json')['source'])


def photos(path, rig, expected):
    need(sha(path)==expected,'photo fingerprint')
    sl = np.s_[408:793,326:1607]
    with np.load(path,allow_pickle=False) as f:
        K,b = f['K'],float(f['baseline_m'])
        k = Rig(1281,385,float(K[0,0]),float(K[1,1]),float(K[0,2])-326,float(K[1,2])-408,b)
        need(rig==k and K[0,1]==K[1,0]==0 and np.array_equal(K[2],[0,0,1]),'calibration')
        images = np.sqrt(np.stack([f[key][sl] for key in ('left','right')]).astype('f4')/4095.)
        masks = np.stack([f[key][sl] for key in ('valid_left','valid_right')])
    need(images.shape==masks.shape==(2,*SHAPE) and masks.dtype==bool and
         np.isfinite(images).all() and ((images>=0)&(images<=1)).all(),'photo data')
    ok = masks.copy()
    ok[0,:,:368] = False
    ok[1,:,-368:] = False
    need(ok.any((1,2)).all(),'loss mask')
    return images,masks,ok


def dist(x):
    x = np.asarray(x,dtype=float)
    need(np.isfinite(x).all(),'nonfinite statistic')
    return dict(n=x.size,mean=float(x.mean()) if x.size else None,
                max=float(x.max()) if x.size else None)


def diff(a,b):
    need(a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)), 'shape or NaN mismatch')
    valid = np.isfinite(a)
    need(np.array_equal(valid,np.isfinite(b)),'infinite mismatch')
    x = abs(a[valid].astype(float)-b[valid].astype(float))
    return dict(changed=int((x!=0).sum()),**dist(x))


def compare(a,b):
    need(a.keys()==b.keys(),'keys')
    return {k:(dict(changed=int((v!=b[k]).sum())) if v.dtype.kind in 'US' else diff(v,b[k]))
            for k,v in a.items()}


def same_ids(src, dst):
    need(validate(src)==validate(dst) and all(np.array_equal(src[k],dst[k]) for k in LINE),
         'lineage changed')


def bounds(p,s):
    d = p[:,2]
    return (d<48)|(d>396), ((s < -11)|(s > -1.5)).any(1)


def geometry(k, state):
    validate(state)
    cov = covariance(state['quat'].astype(float),state['scale'].astype(float))
    mineig = float(np.linalg.eigvalsh(cov).min())
    need(mineig>0,'nonpositive covariance')
    q,G = rc.project(k,state)
    s = np.log(state['scale'].astype(float))
    dp,ds = bounds(q,s)
    rank = np.empty(len(q),np.int32)
    rank[np.lexsort((state['id'],state['xyz'][:,2]))] = np.arange(len(q))
    return dict(q=q,G=G,cov=cov,rank=rank),dict(min_variance_m2=mineig,
               disparity_range=[float(q[:,2].min()),float(q[:,2].max())],
               log_axis_range=[float(s.min()),float(s.max())],
               physical_outside=[int(dp.sum()),int(ds.sum())])


def movement(k, source, target, delta=None):
    same_ids(source,target)
    a,_ = geometry(k,source)
    b,info = geometry(k,target)
    norm = lambda x: np.linalg.norm(x,axis=(1,2))
    rel = lambda x,y: norm(x-y)/norm(x)
    q = b['q']-a['q']
    P = np.array([[1.,0.,-1.],[0.,1.,0.]])
    right = lambda M: P @ M @ P.T
    r = q @ P.T
    err = rel(a['G'],b['G'])
    covgap = norm(a['cov']-b['cov'])
    info.update(world_shift_mm=dist(1000*np.linalg.norm(target['xyz'].astype(float)-source['xyz'],axis=1)),
                covariance_m2=dist(covgap),covariance_rel=dist(rel(a['cov'],b['cov'])),
                joint_rel=dist(err),left_rel=dist(rel(a['G'][:,:2,:2],b['G'][:,:2,:2])),
                right_rel=dist(rel(right(a['G']),right(b['G']))),
                left_px=dist(abs(q[:,:2])),right_u_px=dist(abs(r[:,0])),
                rank=diff(a['rank'],b['rank']),state=compare(source,target))
    if delta is not None:
        active = delta!=0.
        hit = active & (covgap>0) & (abs(r[:,0])>0) & (q[:,2]!=0)
        need(np.isfinite(delta).all() and np.array_equal(hit,active),'incomplete move')
        need(np.max(abs(r[:,0]+delta))<1.e-8 and np.max(abs(q[:,:2]))<1.e-8
             and err.max()<=1.e-8,'moment transport')
        need(all(np.array_equal(source[key],target[key]) for key in ('alpha','gray')) and
             all(np.array_equal(source[key][~active],target[key][~active]) for key in KEYS[:3]),
             'frozen parameter drift')
        # Reverse by the analytic spatial differential, independent of SVD order/sign.
        xyz = source['xyz'].astype(float)
        n = xyz/xyz[:,2,None]
        ratio = b['q'][:,2]/a['q'][:,2]
        H = np.broadcast_to(np.eye(3),a['G'].shape).copy()
        H[:,:,2] += (ratio-1)[:,None]*n
        H *= ratio[:,None,None]
        back = H @ b['cov'] @ H.swapaxes(1,2)
        info.update(reverse_rel=dist(rel(a['cov'],back)),moved=int(hit.sum()))
        need(info['reverse_rel']['max']<=1.e-8,'inverse covariance')
    return info


def visibility(pair):
    return np.column_stack([view['visibility'] for view in pair])


def visible(v):
    return (v>=.5).all(1)


def guard(k,base,decision,bad,renderer=rc.views):
    """Only after a native bound failure. No re-voting or partial-axis clipping."""
    d = {key:val.copy() for key,val in decision.items()}
    active = d['delta']!=0
    need(not bad[~active].any(),'invalid unmoved kernel')
    d['round'] = np.where(bad,0,-1).astype('i4')
    d['reason'] = d['reason'].astype('<U24')
    d['reason'][bad] = 'bound'
    d['delta'][bad] = 0
    history = []
    while True:
        state = rc.transport(k,base,d['delta'])
        v = visibility(renderer(k,state))
        lost = (d['delta']!=0) & ~visible(v)
        if not lost.any():
            return state,d,v,history
        history.append(int(lost.sum()))
        d['round'][lost] = len(history)
        d['reason'][lost] = 'guard_occluded'
        d['delta'][lost] = 0.


def arm_data(k,base,images,masks,arm,old_v):
    if arm=='keep':
        n = len(base['id'])
        dec = dict(delta=np.zeros(n),proposed=np.zeros(n),reason=np.full(n,'keep'),
                   fit=np.full((n,17),np.nan),held=np.full((n,17),np.nan))
        return base,dec,old_v,dict(kernels=n,evaluated=0,attempts=0,pairs=0,
                                   render_checks=0,visibility_lost=0)
    update = rc.relocate(k,base,*images,valid_left=masks[0],valid_right=masks[1],mode=arm)
    need(np.array_equal(visibility(update.before),old_v),'inconsistent original')
    dec = dict(delta=update.delta_px,proposed=update.proposed_px,reason=update.reason,
               fit=update.fit_scores,held=update.check_scores)
    return update.state,dec,visibility(update.after),update.counters


def record(folder,k,base,state,d,v,old_v,details,started):
    step = d['delta']
    moved = step!=0
    need(np.array_equal(moved,d['reason']=='move') and not np.any(moved & ~visible(v)) and
         np.array_equal(d['proposed'][moved],step[moved]),'rejected or invisible')
    movement_info = movement(k,base,state,step)
    why,nums = np.unique(d['reason'],return_counts=True)
    pack(folder/'state.npz',**state)
    pack(folder/'decision.npz',**d)
    pack(folder/'visibility.npz',before=old_v,after=v)
    need(all(np.array_equal(state[k],val) for k,val in read(folder/'state.npz').items()),'CPU disk')
    data = dict(details=details,geometry=movement_info,
                reasons={w:int(n) for w,n in zip(why,nums,strict=True)},
                lost_visible=int(np.sum(visible(old_v)&~visible(v))),
                new_visible=int(np.sum(~visible(old_v)&visible(v))),
                weights=diff(old_v,v), files=files(folder), seconds=round(time.perf_counter()-started,6))
    write(folder/'done.json',data)
    print(folder.name,'moved',int(moved.sum()),'time',data['seconds'],flush=True)
    return data


def controls(root):
    result = {}
    for file in ('decision','state'):
        result[file] = compare(*[arrays(root/m/(file+'.npz')) for m in ('volume','image')])
    return result


def cpu(photo,zer,out):
    cfg = inputs()
    need(not out.exists(),'new run only')
    need(all(sha(zer/v)==cfg['source'][u] for u,v in LOCKS.items()),'E073 source')
    k = Rig(**load(zer/'settings.json')['camera'])
    images,masks,ok = photos(photo,k,cfg['photo'])
    out.mkdir(parents=True,exist_ok=False)
    for dst,src in LOCKS.items():
        with (zer/src).open('rb') as f,(out/dst).open('xb') as g:
            shutil.copyfileobj(f,g)
        need(sha(out/dst)==cfg['source'][dst],'source changed')
    base = read(out/'base.npz')
    need(len(base['id'])==N,'original count')
    _,initial = geometry(k,base)
    old_v = visibility(rc.views(k,base))
    info = {}
    for arm in CPU:
        folder = out/'cpu'/arm
        folder.mkdir(parents=True)
        t = time.perf_counter()
        state,dec,v,counts = arm_data(k,base,images,masks,arm,old_v)
        usable = np.isfinite(dec['fit'][:,0])
        need(np.array_equal(np.isfinite(dec['fit']),np.isfinite(dec['held'])) and
             np.all(np.isfinite(dec['fit'])==usable[:,None]),'attempts')
        if arm=='volume':
            shared = usable
        if arm!='keep':
            need(np.array_equal(usable,shared) and counts['pairs']==3264*int(usable.sum()),'support')
        info[arm] = record(folder,k,base,state,dec,v,old_v,counts,t)
    need(inputs()==cfg and sha(photo)==cfg['photo'],'CPU inputs')
    cfg.update(camera=vars(k), arms=list(ARMS), seed=SEED, steps=30, numpy=np.__version__,
               scipy=scipy.__version__, python=sys.version.split()[0], mask=masks.sum((1,2)).tolist(),
               loss_mask=ok.sum((1,2)).tolist())
    write(out/'cpu.json',dict(config=cfg,files=files(out),initial=initial,
                              arms=info,controller=controls(out/'cpu')))
    print('cpu',sha(out/'cpu.json'),flush=True)


def checked(out,stage, public=True):
    name = stage+'.json'
    if public:
        need(sha(out/name)==sha(HOME/name),'uncommitted or changed '+stage)
    doc = load(out/name)
    need(all(sha(out/f)==h for f,h in doc['files'].items()),'integrity '+stage)
    cfg = load(out/'cpu.json')['config']
    need(all(cfg[key]==v for key,v in inputs().items()),'code or sources')
    return doc


def protect(out):
    probe = checked(out,'probe')
    need(probe['failed'],'no protection allowed')
    k = Rig(**load(out/'camera.json')['camera'])
    base = read(out/'base.npz')
    old_v = visibility(rc.views(k,base))
    result = {}
    for arm in CPU:
        t = time.perf_counter()
        folder = out/'protected'/arm
        folder.mkdir(parents=True)
        original = arrays(out/'cpu'/arm/'decision.npz')
        bad = arrays(out/'probe'/(arm+'.npz'))['bad']
        state,d,v,history = guard(k,base,original,bad)
        result[arm] = record(folder,k,base,state,d,v,old_v,dict(bound=int(bad.sum()),rounds=history),t)
    write(out/'protected.json',dict(files=files(out),arms=result,controller=controls(out/'protected')))
    print('protected',sha(out/'protected.json'),flush=True)
