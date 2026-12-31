"""R372 只读逐槽复核。仅用公共锁、锁内工件和授权的照片，绝不加载参考。"""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def eq(x,y):
    np.testing.assert_array_equal(x,y)


def sample_check(image,mask,bank,valid,slope,log,samples):
    # 独立按槽、行、列构造抽样表并按坐标重组四窗。
    j,y,x = np.where((valid & mask[...,None]).transpose(2,0,1))
    for k,v in [('x',x),('y',y),('slot',j)]:
        eq(v,samples[k])
    t = np.arange(-3,4)
    dx,dy = np.tile(t,7),np.repeat(t,7)
    z = y,x,j
    delta = np.tile([0.,-1.,1.,0.],(len(y),1))
    delta[:,3] = log['delta'][z]
    xr = x[:,None]+dx-bank[z][:,None]-slope[y,x,0,None]*dx-slope[y,x,1,None]*dy
    xr = xr[:,None,:]-delta[:,:,None]
    np.testing.assert_allclose(samples['xr'],xr,rtol=0,atol=1.e-10)
    idx = np.floor(samples['xr']).astype(int)
    fract = samples['xr']-idx
    rows = y[:,None,None]+dy
    right = image[1][rows,idx]*(1-fract)+image[1][rows,np.minimum(idx+1,bank.shape[1]-1)]*fract
    right -= right.mean(axis=2,keepdims=True)
    np.testing.assert_allclose(samples['right'],right,rtol=0,atol=1.e-13)
    left = image[0][y[:,None]+dy,x[:,None]+dx]
    left -= left.mean(axis=1,keepdims=True)
    nl = np.linalg.norm(left,axis=-1)[:,None]
    nr = np.linalg.norm(right,axis=-1)
    numer = (left[:,None,:]*right).sum(-1)
    corr = np.where((nl>.0007)&(nr>.0007),numer/np.maximum(nl*nr,1.e-30),-2.)
    np.testing.assert_allclose(log['samples'][z],corr,rtol=0,atol=1.e-9)


def arm(out,name,policy,cnt,bank,valid,backup,mask,image):
    result = arrays(out/(name+'.npz'))
    trace = arrays(out/(name+'_trace.npz'))
    log = arrays(out/(name+'_votes.npz'))
    taps = arrays(out/(name+'_samples.npz'))
    original = bank[...,0]
    has = np.isfinite(original)
    s = result['slopes']
    inactive = (~np.isfinite(s).all(-1)) | (np.abs(s).sum(-1)>.75)
    eq(inactive,result['zeroed'])
    s[inactive] = 0.
    sample_check(image,mask,bank,valid,s,log,taps)
    eq(valid,np.isfinite(log['samples']).all(-1))
    eq(valid,np.isfinite(trace['estimate']))
    eq(log['samples'][...,0],trace['mid'])
    best = np.where(has,trace['mid'][...,0],-np.inf)
    locked = has & (~valid[...,0] | (best < -1))
    winning = np.full(has.shape,-1)
    out_d = backup.copy()
    raw_penalty = np.zeros_like(valid)
    for i in range(bank.shape[2]):
        attempted = valid[...,i]
        iy,ix = np.where(attempted)
        ix3 = iy,ix,i
        z = bank[ix3]
        mid,lo,hi,extra = log['samples'][ix3].T
        bend = 2*mid-lo-hi
        fit = ((mid>0)&(lo>=-1)&(hi>=-1)&(mid>lo)&(mid>hi)&(bend>1.e-6))
        # 按视差升序独立选择同分首项。原臂只允许中心。
        pre = np.stack([lo,mid,hi],axis=1)
        if policy == 'strict':
            shift = np.zeros_like(z)
            score = mid
        else:
            pre[z<=1,0] = -2.
            pos = pre.argmax(1)
            score = pre.max(1)
            shift = np.where(score < -1,0.,pos-1.)
        fourth = np.zeros_like(z)
        fourth[fit] = np.clip((hi[fit]-lo[fit])/(2*bend[fit]),-.5,.5)
        if policy == 'endpoints':
            fourth[~fit] = shift[~fit]*.5
        eq(fourth,log['delta'][ix3])
        use = (extra>score) & (z+fourth>0)
        submit = z+np.where(use,fourth,shift)
        value = np.where(use,extra,score)
        eligible = fit if policy=='strict' else value>0
        eq(eligible,trace['peak'][ix3])
        eq(submit,trace['estimate'][ix3])
        eq(value,trace['score'][ix3])
        base = original[attempted]
        extra_cost = abs(submit-base)>1
        raw_penalty[ix3] = abs(z-base)>1
        eq(eligible & extra_cost,log['penalized'][ix3])
        eq(eligible & extra_cost & ~raw_penalty[ix3],log['entered'][ix3])
        eq(eligible & ~extra_cost & raw_penalty[ix3],log['left'][ix3])
        adjusted = np.where(extra_cost,value-2/49,value)
        eq(adjusted,log['adjusted'][ix3])
        compete = eligible & ~locked[attempted]
        eq(compete,log['competes'][ix3])
        changed = compete & (adjusted>best[attempted]+1.e-9)
        eq(changed,log['updated'][ix3])
        sel = iy[changed],ix[changed]
        out_d[sel] = submit[changed]
        best[sel] = adjusted[changed]
        winning[sel] = i
    for k in ('penalized','entered','left'):
        assert cnt[k]['proposed'] == int(log[k].sum())
        assert cnt[k]['competing'] == int((log[k]&log['competes']).sum())
        assert cnt[k]['updated'] == int((log[k]&log['updated']).sum())
        assert cnt[k]['winner'] == int((log[k]&(winning[...,None]==np.arange(5))).sum())
    eq(winning,result['winner'])
    eq(out_d,result['d'])
    eq(winning>=0,result['reason']==0)
    fallback = np.where(has,0,np.where(np.isfinite(bank[...,1]),1,4))
    eq(np.where((winning<0)&np.isfinite(backup),fallback,-1),result['fallback'])
    assert cnt['samples'] == int(valid.sum())*196
    assert cnt['answered'] == np.isfinite(out_d).sum()
    assert not np.any(has & ~np.isfinite(out_d))
    print(name,'verified',len(taps['y']),'sampled slots',flush=True)
    return result


def main(photo,out):
    lock = out/'predictions.json'
    assert sha(lock)==sha(ROOT/'06_实验与结果/records/E075/predictions.json')
    doc = json.loads(lock.read_text(encoding='utf8'))
    assert sha(photo)==doc['inputs']['photo']
    for name,h in doc['files'].items():
        assert sha(out/name)==h,name
    b = arrays(out/'common_bank.npz')
    bank,valid,backup = b['bank'],b['usable'],b['backup']
    eq(bank[...,0],arrays(out/'original.npz')['d'])
    eq(bank[...,4],arrays(out/'zer.npz')['d'])
    mask = np.zeros(backup.shape,bool)
    mask.flat[np.random.Generator(np.random.PCG64(364)).choice(mask.size,256,replace=False)] = True
    with np.load(photo,allow_pickle=False) as f:
        image = [np.sqrt(f[k][408:793,326:1607].astype('f4')/4095.).astype(float)
                 for k in ('left','right')]
    saved = {}
    for name,cnt in doc['counts'].items():
        result = arm(out,name,doc['config']['arms'][name]['policy'],cnt,bank,valid,backup,mask,image)
        if name in ('trained','flip'):
            saved[name] = result['winner']
    keep = np.any(valid,axis=2)
    i,j = saved['trained'],saved['flip']
    y,x = np.where(keep & (i>=0) & (j>=0) & (i!=j))
    distinct = np.count_nonzero(bank[y,x,i[y,x]]!=bank[y,x,j[y,x]])
    g = doc['prediction_one']
    assert (g['n'],g['swap'],g['distinct']) == (int(keep.sum()),len(y),distinct)
    assert g['pass_one']==(100*len(y)>=int(keep.sum()))
    print(g)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    main(*map(Path,sys.argv[1:]))
