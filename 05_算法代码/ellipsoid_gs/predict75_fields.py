"""E075 同像干预。重读五份已锁实体，另写 median；不读左右照片或评价。"""
import sys
from pathlib import Path

import predict74 as old
import numpy as np
import field
import lift74
import orbit75 as orbit

sys.path.insert(0, str(old.REV/'R368'))
import audit as ref
import replay as rays

ARMS = ('trained','flip','ordered','thin','neutral','median')
check = old.check
equal = np.testing.assert_array_equal


def median_target(model):
    rho = model['rho']
    value = float(np.median(rho[np.isfinite(rho)]))
    lo,hi = np.maximum(0.,model['lo']), model['hi']
    width = hi-lo
    target = np.full(len(lo),np.nan)
    ok = width > orbit.TINY_INTERVAL
    pad = width[ok]*1.e-6
    target[ok] = np.clip(value,lo[ok]+pad,hi[ok]-pad)
    return value,target


def median_field(src,cam):
    value,target = median_target(orbit.family(src,cam))
    state,act = orbit.update(src,cam,requested=target)
    # 自定义目标分支由调用方补查正序。只退回对应行，不改尺度或阈值。
    wrong = act['applied'] & (orbit.family(state,cam)['rho'] <= 0)
    for k in ('scale','quat'):
        state[k][wrong] = src[k][wrong]
    act['applied'][wrong] = False
    act['reason'][wrong] = 'roundtrip_order'
    act['expected'][wrong] = act['source'][wrong]
    return value,state,act


def thickness(src,C,state,P,cam,applied):
    """从重读的物方矩求未加屏幕模糊时左右精确条件方差及其平方根。"""
    _,_,v0,a0,b0 = rays.parameters(src,C,cam)
    _,_,v1,a1,b1 = rays.parameters(state,P,cam)
    w0,w1 = ref.right_conditional(src,C,cam),ref.right_conditional(state,P,cam)
    out = {}
    for key,u,v,x,y in [('left',v0,v1,b0,b1), ('right',w0,w1,a0,a1)]:
        check(np.all(u>0) and np.all(v>0), 'nonpositive conditional variance')
        out[key] = {}
        for name,mask in [('all',np.ones_like(applied)),('applied',applied)]:
            out[key][name] = dict(n=int(mask.sum()),variance_delta_px2=ref.stats(abs(v-u)[mask]),
                sigma_delta_px=ref.stats(abs(np.sqrt(v)-np.sqrt(u))[mask]),
                normalized_variance_delta=ref.stats(abs(v/y-u/x)[mask]))
    return out


def median_check(src,C,state,P,cam,act,bounds,value):
    """独立按三维谱二分界、回读两眼边际判定，含退回行。"""
    for k in src:
        check(src[k].dtype == state[k].dtype,'dtype')
        if k not in ('quat','scale'):
            equal(src[k],state[k])
        else:
            equal(src[k][~act['applied']],state[k][~act['applied']])
    equal(src['id'],act['id'])
    rho,grad,t,a,b = rays.parameters(state,P,cam)
    before = rays.parameters(src,C,cam)[0]
    lo,hi,_,clamp = bounds
    equal(act['clipped'],clamp)
    low = np.maximum(0.,lo)
    width = hi-low
    feasible = (width > 1.e-10) & ~clamp
    target = np.clip(value,low+1.e-6*width,hi-1.e-6*width)
    applied = act['applied']
    error = abs(rho-np.where(applied,target,before))
    qerr = abs(np.linalg.norm(state['quat'].astype(float),axis=1)-1)
    eig = np.linalg.eigvalsh(P)
    iv = max(abs(lo-act['lo']).max(),abs(hi-act['hi']).max())
    med_gap = abs(np.median(before[np.isfinite(before)])-value)
    p,q = [rays.screen(state,P,cam,i,False)[1] for i in (0,1)]
    p,q = p[:,0,1]/p[:,1,1],q[:,0,1]/q[:,1,1]
    inv = abs(p*grad[:,0]+grad[:,1]-(p-q))
    scale = state['scale']
    disp = cam['fx']*cam['base']/state['xyz'][:,2].astype(float)
    ok = (iv <= 1.e-7 and med_gap <= 1.e-7 and np.array_equal(feasible,applied)
          and scale.min() >= orbit.S_MIN and scale.max() <= orbit.S_MAX
          and np.all((disp >= 48) & (disp <= 396)) and qerr.max() <= 2.e-6
          and eig.min() > 0 and np.all(abs(rho)<1) and np.all(t>0)
          and inv.max()<1.e-7 and error.max() <= 1.e-4 and applied.mean()>=.95
          and np.all(rho[applied]>0))
    why,cnt = np.unique(act['reason'],return_counts=True)
    return dict(passed=bool(ok),median=value,median_independent_abs_diff=float(med_gap),
                positive_width_too_small=int((width<=1.e-10).sum()),frustum=int(clamp.sum()),
                median_below=int(((value<low+1.e-6*width)&feasible).sum()),
                median_above=int(((value>hi-1.e-6*width)&feasible).sum()),
                reason={k:int(n) for k,n in zip(why,cnt)},interval_check_max=float(iv),
                decision_mismatches=int((feasible!=applied).sum()),
                max_norm_error=float(qerr.max()),min_variance_m2=float(eig.min()),
                max_rho_error=float(error.max()),max_invariant_direction_error=float(inv.max()),
                scale_m=[float(scale.min()),float(scale.max())],rho=ref.stats(rho),
                changed=int((ref.norm(P-C)/ref.norm(C)>1.e-6).sum()))


def checked(folder, src,cam, name, register, store):
    """五臂先验公开指纹，动作对照更新器字节再打开。median 开新包并回读。"""
    median = name == 'median'
    value = None
    if median:
        value,expected,actions = median_field(src,cam)
        store('median/final',expected)
        store('median/actions',dict(id=src['id'],**actions))
    else:
        expected,actions = orbit.update(src,cam,name)
        register(name+'/actions.npz',old.signature(id=src['id'],**actions))
    state = field.read(folder/'final.npz')
    with np.load(folder/'actions.npz',allow_pickle=False) as f:
        meta = dict(f)
    for got, wanted in [(state,expected),(meta,dict(id=src['id'],**actions))]:
        check(set(got)==set(wanted),'fields')
        for k in wanted:
            check(got[k].dtype == wanted[k].dtype, 'dtype')
            equal(got[k],wanted[k])
    computed = lift74.lift(folder/'final.npz',cam)
    if median:
        store('median/lift',computed)
    slopes,valid = ref.curves(folder,computed,cam)
    return state,meta,slopes['volume'],int(valid.sum()),value


def all_fields(zer,external,out,register,store,timed):
    src,cam = ref.build.read_input(zer)
    C = rays.decode(src)
    bounds = timed('spectrum',ref.spectrum_check,src,C,cam)
    frames = [timed('render_original_'+str(i),rays.raster,src,C,cam,i) for i in (0,1)]
    reports,slopes = {},{}
    for name in ARMS:
        folder = (out if name=='median' else external)/name
        state,act,s,n,value = timed('reload_lift_'+name,checked,folder,src,cam,name,register,store)
        P = rays.decode(state)
        applied = act['applied']
        row = dict(volume_valid=n,applied=int(applied.sum()),total=len(applied))
        if name == 'median':
            row['physical'] = median_check(src,C,state,P,cam,act,bounds,value)
        else:
            row['physical'] = ref.physical(src,C,state,P,cam,act,name,bounds)
        row['thickness'] = thickness(src,C,state,P,cam,applied)
        diff = ref.norm(P-C)/ref.norm(C)
        row['changed_relative_1e6'] = int((diff>1.e-6).sum())
        row['max_relative_covariance_change'] = float(diff.max())
        row['changed_binary'] = int(((state['scale']!=src['scale']).any(1) |
                                      (state['quat']!=src['quat']).any(1)).sum())
        row['sign_ok'] = True
        if name == 'flip':
            before = rays.parameters(src,C,cam)[0]
            after = rays.parameters(state,P,cam)[0]
            row['sign_ok'] = bool(np.all((before==0) | ~applied | (before*after<0)))
        for i,side in enumerate(('left','right')):
            row[side] = timed('render_'+name+'_'+side,ref.compare_eye,src,C,frames[i],state,P,cam,i)
        row['passed'] = all(row[k]['passed'] for k in ('physical','left','right')) and row['sign_ok']
        reports[name] = row
        slopes[name] = s
        print('field',name,row['applied'],row['changed_relative_1e6'],row['passed'],flush=True)
    return reports,slopes
