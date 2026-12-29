"""Use a separate scoring process. Read only frozen T11 fields and historical support."""
import sys
from pathlib import Path
import importlib.util
import numpy as np
from trial56 import KEYS,TOPS,REC,load,save,need,signature

AUX=REC.parent/'reviews'
def imports():
    audit=importlib.util.spec_from_file_location('t11_audit',AUX/'R258/audit.py')
    r=importlib.util.module_from_spec(audit)
    audit.loader.exec_module(r)
    return r

def read_bands(r,k,a,run):
    ids=np.flatnonzero(a['all'])
    dest={m:[] for m in ['C','Z','T','X','XZ']}
    for i,y in enumerate(TOPS):
        with np.load(run/f'{k}_{y}.npz',allow_pickle=False) as src:
            indexes=src['ids']
            expect=np.full(96*1936,-1,dtype=int)
            expect[indexes]=np.arange(len(indexes))
            lookup=expect.reshape(96,1936)[16:80,r.START:r.END]
            need(np.array_equal(lookup>=0,np.isfinite(a['disp'][i])),'prediction locations')
            choose=lookup[a['all'][i]]
            need((choose>=0).all(),'coverage')
            for m in dest:
                dest[m].append(src[m][choose])
    result={m:np.concatenate(v,axis=0) for m,v in dest.items()}
    need(all(len(v)==len(ids) for v in result.values()),'prediction length')
    return result

def domains(r,a,k):
    from scipy.ndimage import find_objects,minimum_filter
    m=a['all']
    parts={t:a[t][m] for t in ('all','fine','gross','rescued','both')}
    parts.update(mid=(~a['gross']&~a['fine'])[m],new=(~a['gross']&a['p_gross'])[m])
    labels,_=r.label(a,'four')
    big=np.zeros_like(m)
    refs=r.rows(AUX/'R261/blocks.csv')
    for ell,box in enumerate(find_objects(labels),1):
        if max(s.stop-s.start for s in box[1:])<=100:
            continue
        ids=np.where(labels==ell)
        first=r.TOPS[int(ids[0][0])]+16
        xmin=int(ids[2].min())+r.START
        ref,=[v for v in refs if v['pair']==k and int(v['first_row'])==first and int(v['xmin'])==xmin]
        area=labels==ell
        need((area.sum(),a['rescued'][area].sum())==(int(ref['n']),int(ref['rescued'])),'R261')
        token=f'blob_{first}_{xmin}'
        inner=minimum_filter(area,size=(1,35,35),mode='constant',cval=0)
        parts[token]=area[m]
        parts[token+'_inside']=inner[m]
        big|=area
    inner=minimum_filter(big,size=(1,35,35),mode='constant',cval=0)
    parts.update(big=big[m],inside=inner[m],outside=(a['gross']&~big)[m],rim=(big&~inner)[m])
    return parts

def score(pred,truth,dref,fb,z0):
    # Position-wise absolute disparity and depth are independently minimized.
    d,z,ties=pred
    has=d>0
    ok=has.any(axis=1)
    dd=np.where(has,abs(d-dref[:,None]),np.inf)
    dz=np.where(has,abs(z-truth[:,None]),np.inf)
    px=dd.min(axis=1)
    err=dz.min(axis=1)
    before=abs(z0-truth)
    hit=px<=1
    both=has.all(axis=1)
    return dict(found=ok,complete=both,half=px<=.5,one=hit,two=px<=2,meter=err<=1,
                quarter=err<=np.minimum(1.,.25*before),fallback_err=np.where(ok,err,before),
                best_err=np.where(ok,err,0.),best_disp=np.where(ok,px,0.),
                tied=(ties>1).any(axis=1),tie_one=(ties>1).any(axis=1)&hit,
                first_only=(dd[:,0]<=1)&(dd[:,-1]>1),last_only=(dd[:,0]>1)&(dd[:,-1]<=1))

def compute(k,paths,locks,run,r):
    base,photo,_=paths
    ref=r.reference(base,k[0],locks[0])
    a=r.pair_data(k,paths,locks,ref)
    records=read_bands(r,k,a,run)
    gr=domains(r,a,k)
    m=a['all']
    t,dref=(r.crop(v)[m] for v in ref[1:])
    info=locks[1][k]
    with r.archive(base/'run/inputs'/(k+'.npz'),info['input_sha256']) as inp:
        fb=float(inp['K'][0,0])*float(inp['baseline_m'])
    with r.archive(photo/(k+'.npz'),info['prediction_sha256']) as c:
        dp=r.crop(c['disparity_px'])[m].astype(float)
    ds=a['disp'][m]
    z0,zp=t+a['ez'][m],t+a['ep'][m]
    def select(x,cols):
        sub=x[:,cols,:]
        d=sub[:,:,0].astype(float)
        return d,fb/np.where(d>0,d,1.),sub[:,:,3]
    cand={}
    for name,x in records.items():
        cand[name]=select(x,[0,1])
        if name in ('T','Z','C'):
            cand[name+'dual']=select(x,[0,2])
            cand[name+'small']=select(x,[0,3])
        if name=='T':
            cand['T15']=select(x,[0])
            cand['T31']=select(x,[2])
    def baseline(d,z):
        return d[:,None],z[:,None],np.zeros((len(d),1),dtype=int)
    cand['raw']=baseline(ds,z0)
    cand['photo']=baseline(dp,zp)
    def combine(left,right):
        return tuple(np.column_stack((u,v)) for u,v in zip(left,right))
    cand['old']=combine(cand['raw'],cand['photo'])
    cand['old_T']=combine(cand['old'],cand['T'])
    gr['matched']=gr['gross']&(cand['T'][0]>0).all(axis=1)&(cand['X'][0]>0).all(axis=1)
    out=[]
    for name,choices in cand.items():
        data=score(choices,t,dref,fb,z0)
        for group,sel in gr.items():
            row=dict(pair=k,layer=group,mode=name,n=int(sel.sum()),slots=choices[0].shape[1])
            for field,values in data.items():
                v=values[sel].sum()
                row[field]=int(v) if values.dtype.kind=='b' else float(v)
            out.append(row)
    return out

def main(base,photo,e49,run,dest):
    need(not dest.exists(),'fresh output')
    need(signature(run)==load(run/'predictions.json')==load(REC/'E056/predictions.json'),'lock')
    r=imports()
    locks=r.locks()
    rows=[]
    for k in KEYS:
        rows+=compute(k,(base,photo,e49),locks,run,r)
        print('scored',k,flush=True)
    save(dest,dict(rows=rows))

if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('POLAR_BASE E044_PRED E049_RUN E056_RUN SCORES_NEW')
    main(*map(Path,sys.argv[1:]))
