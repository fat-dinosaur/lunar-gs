"""Assess E053 frozen evidence. The full B sweep is a hindsight bound only."""
import argparse,sys,hashlib
from pathlib import Path
import numpy as np
from trial53 import signature
from trial51 import REC,KEYS,TOPS,load,sha,inputs,need,save
from score49 import masks,metrics,borders,opened
from switch53 import MODES,routing,movement

def data(key,base,photo,e49,run):
    name=key+'.npz'
    station=key[0]
    with opened(base/'eval'/(station+'.npz'),load(REC/'E042/scores.json')[station]['reference_sha256']) as a:
        q=a['q'].astype(bool)
        z=a['depth_m'].astype(float)
        dg=a['disparity_px'].astype(float)
    border=borders(z,q)
    with opened(base/'run/predictions'/name,load(REC/'E044/predictions.json')['views'][key]['sgbm_sha256']) as a:
        z42=a['depth_m'].astype(float)
    _,valid,fb,d0=inputs(base/'run',photo,key,'sgbm')
    _,_,_,d1=inputs(base/'run',photo,key,'photo')
    locked=load(REC/'E049/predictions.json')['blocks']
    bins=[]
    for top in TOPS:
        sl=slice(top,top+96)
        support=valid[0,sl]&np.isfinite(d0[sl])
        live=support.copy()
        live[:16]=False
        live[80:]=False
        score=live&q[sl]
        b=dict(truth=z[sl][score],dref=dg[sl][score],border=border[sl][score],
               d42=d0[sl][score],z42=z42[sl][score])
        for i,d in enumerate((d0,d1)):
            block=f'{key}_{("sgbm","photo")[i]}_{top}'
            with opened(e49/block/'init.npz',locked[block]['files']['init.npz']) as a:
                need(np.array_equal(a['mask'].astype(bool),support) and
                     np.array_equal(a['start'],d[sl][support].astype('float32')),'same support')
                b['base'+str(i)]=a['raw'][score[support]].astype(float)
        with np.load(run/f'{key}_{top}.npz',allow_pickle=False) as v:
            for tag in v.files:
                b[tag]=v[tag][...,score[live]]
        need(np.array_equal(b['d0'],b['d42']) and np.array_equal(b['d1'],d1[sl][score]),'candidates')
        bins.append(b)
    b={k:np.concatenate([a[k] for a in bins],axis=-1) for k in bins[0]}
    b.update(raw=b['base0'],start=b['d0'])
    return b,fb

def output(v,fb,mode,sel):
    z0=np.where(sel,v['base1'],v['base0'])
    dd=movement(v,mode,sel)
    d=np.where(sel,v['d1'],v['d0'])
    z=np.where(dd==0,z0,fb/(d+dd))
    need(np.all(z>0) and np.all(np.isfinite(z)),'positive depth')
    return z,z0,dd

def threshold_columns(v,fb):
    allmask=np.ones(len(v['raw']),bool)
    fine=masks(v,allmask)['fine']
    a,b=(abs(output(v,fb,'G',m)[0]-v['truth']) for m in (~allmask,allmask))
    return (abs(v['d1']-v['d0']),(a>1).astype(int),(b>1).astype(int),
            a*fine/(fine.sum()*len(KEYS)),b*fine/(fine.sum()*len(KEYS)))

def sweep(gap,g0,g1,e0,e1,limit=26000):
    # Process tied positive gaps together. A cut equal to a gap excludes that group.
    ix=np.flatnonzero(gap>0)
    order=ix[np.argsort(-gap[ix],kind='stable')]
    d=gap[order]
    if not len(order):
        ends=np.empty(0,dtype=int)
    else:
        ends=np.flatnonzero(np.diff(d,append=0.)!=0)
    cuts=np.r_[d[np.r_[0,ends[:-1]+1]] if len(d) else [],0.]
    nr=np.r_[0,ends+1]
    gross=g0.sum()+np.r_[0,np.cumsum(g1[order]-g0[order])[ends]]
    err=e0.sum()+np.r_[0.,np.cumsum(e1[order]-e0[order])[ends]]
    need(len(cuts)==len(gross)==len(err)==len(nr),'sweep sizes')
    h=hashlib.sha256()
    for a in (cuts,gross,err,nr):
        h.update(a.tobytes())
    ok=np.flatnonzero(gross<=limit)
    r=dict(thresholds=len(cuts),feasible=len(ok),min_gross=int(gross.min()),
           min_fine=float(err.min()),curve_sha256=h.hexdigest())
    # Descending thresholds; ties use the first threshold.
    if len(ok):
        j=ok[np.argmin(err[ok])]
        r.update(cut=float(cuts[j]),gross=int(gross[j]),fine=float(err[j]),selected=int(nr[j]))
    return r

def evaluate(key,v,fb,diag):
    pred,signals=routing(v)
    if diag['feasible']:
        pred['hindsight']=abs(v['d0']-v['d1'])>diag['cut']
    regions=masks(v,np.ones(len(v['raw']),bool))
    rows=[]
    def tail(a):
        return np.maximum(abs(a-v['truth'])-1.,0.)
    for method,choice in pred.items():
        out,source,step=output(v,fb,method,choice)
        err=abs(out-v['truth'])
        raw=abs(v['raw']-v['truth'])
        for s,mask in regions.items():
            if s.startswith('start_'):
                continue
            r=metrics(out,v['truth'],v['dref'],fb,mask,v['raw'],v['z42'],out)
            def count(b):
                return int((mask&b).sum())
            e={k:count(a) for k,a in signals.items()} if method=='raw' else {}
            e.update(selected=count(choice),moved=count(step!=0),
                     down=count(err<raw-1.e-8),up=count(err>raw+1.e-8),
                     peak_gross=count(abs(source-v['truth'])>1),
                     extra_local=float((tail(out)[mask]-tail(source)[mask]).sum()),
                     gain=float(np.maximum(raw-err,0.)[mask].sum()),
                     loss=float(np.maximum(err-raw,0.)[mask].sum()))
            rows.append(dict(pair=key,mode=method,layer=s,**e,**r))
    return rows

def main(base,photo,e49,run,dest):
    need(not dest.exists(),'fresh path')
    need(signature(run)==load(REC/'E053/predictions.json')==load(run/'predictions.json'),'freeze')
    dataset={k:data(k,base,photo,e49,run) for k in KEYS}
    a=[threshold_columns(v,fb) for v,fb in dataset.values()]
    diag=sweep(*[np.concatenate(ds) for ds in zip(*a)])
    rows=[]
    for k in KEYS:
        rows+=evaluate(k,*dataset[k],diag)
        print('evaluated',k,flush=True)
    save(dest,dict(rows=rows,diagnostic=diag))

if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('E042_LOCAL E044_PREDICTIONS E049_TRAIN E053_TRAIN NEW_OUTPUT')
    main(*map(Path,sys.argv[1:]))
