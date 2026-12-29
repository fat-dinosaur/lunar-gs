"""Only this separate stage joins the frozen E054 predictions to the T11 scan."""
from pathlib import Path
import sys
import numpy as np
from trial54 import signature
from trial51 import REC,KEYS,TOPS,need,load,save,inputs
from read54 import MODES
from score49 import borders,masks,metrics,opened

def join(k,base,e49,e51,run):
    station=k[0]
    with opened(base/'eval'/(station+'.npz'),load(REC/'E042/scores.json')[station]['reference_sha256']) as a:
        truth=a['depth_m'].astype(float)
        ref_d=a['disparity_px'].astype(float)
        q=a['q'].astype(bool)
    with opened(base/'run/predictions'/(k+'.npz'),load(REC/'E044/predictions.json')['views'][k]['sgbm_sha256']) as a:
        z42=a['depth_m'].astype(float)
    _,v,fb,d0=inputs(base/'run',None,k,'sgbm')
    border=borders(truth,q)
    l49=load(REC/'E049/predictions.json')['blocks']
    l51=load(REC/'E051/predictions.json')['records']
    bins=[]
    for y in TOPS:
        s=slice(y,y+96)
        tag=f'{k}_sgbm_{y}'
        with opened(e49/tag/'init.npz',l49[tag]['files']['init.npz']) as a:
            active=a['mask'].astype(bool)
            need(np.array_equal(active,np.isfinite(d0[s])&v[0,s]),'identical support')
            test=active.copy()
            test[:16]=False
            test[80:]=False
            scored=test&q[s]
            start=d0[s][scored]
            raw=a['raw'][scored[active]].astype(float)
        with opened(e51/tag/'PC.npz',l51[tag]['files']['PC.npz']) as a:
            pc=a['d'][scored[test]]
        t=truth[s][scored]
        sub=np.full_like(scored,np.nan,dtype=float)
        sub[scored]=t
        padded=np.pad(sub,1,constant_values=np.nan)
        r,c=np.nonzero(scored)
        residual=np.maximum.reduce([abs(padded[r+1+i,c+1+j]-t)
                                   for i,j in ((1,0),(-1,0),(0,1),(0,-1))])
        b=dict(truth=t,dref=ref_d[s][scored],z42=z42[s][scored],start=start,d42=start,
               raw=raw,border=border[s][scored],variation=residual*1000.)
        with np.load(run/f'{k}_{y}.npz',allow_pickle=False) as a:
            need(np.array_equal(a['active'],active),'seed mask')
            f=a['fit'][scored[active]]
            b['shape']=f[:,1,5]
            b['full']=f[:,1,15]==49
            b['alpha']=f[:,1,6]
            b['good']=f[:,1,14]==0
            b['loss0']=f[:,0,3]
            b['loss1']=f[:,1,3]
            normal=a['normal'][scored[active]]
            xyz=a['mean'][scored[active]]
            cov=a['cov'][scored[active]]
            need(np.allclose((normal**2).sum(axis=1),1.,rtol=1.e-11,atol=1.e-12) and
                 np.all(np.isfinite(cov)) and np.all((normal*xyz).sum(axis=1)>0),'geometry')
        with np.load(run/f'{k}_{y}_out.npz',allow_pickle=False) as a:
            need(set(a.files)==set(MODES) and np.array_equal(a['raw'],d0[s][test]),'frozen inputs')
            for m in MODES:
                d=a[m][scored[test]]
                if m=='IP':
                    need(np.array_equal(d,pc),'PC7 consistency')
                if m=='AQ':
                    need(np.allclose(xyz[:,2],fb/d,rtol=1.e-12,atol=1.e-12),'metric center')
                if m in ('raw','IP','IQ','AP','AQ','BP','BQ','IL','AL','BL'):
                    need((abs(d-start)<=.80000001).all(),'conditional motion limit')
                b['pred'+m]=np.where(d==start,raw,fb/d)
                b['cross'+m]=abs(d-start)>.80000001
        bins.append(b)
    return {tag:np.concatenate([b[tag] for b in bins]) for tag in bins[0]},fb

def evaluate(k,b,fb):
    s=masks(b,np.ones(len(b['raw']),bool))
    valid=np.isfinite(b['variation'])
    cuts=np.quantile(b['variation'][valid],[.25,.50,.75])
    group=np.where(valid,1+np.searchsorted(cuts,b['variation'],side='left'),0)
    s={a:v for a,v in s.items() if not a.startswith('start_')}
    s.update({'f'+str(n):s['fine']&(group==n) for n in range(5)})
    fine=s['fine']
    rows=[]
    for m in MODES:
        z=b['pred'+m]
        t=b['truth']
        err=z-t
        bias=np.median(err[fine])
        delta=abs(err)-abs(b['raw']-t)
        center=b['pred'+(m[0]+('Q' if m[1] in 'QWSL' else 'P'))] if m!='raw' else b['raw']
        for st,keep in s.items():
            measures=metrics(z,t,b['dref'],fb,keep,b['raw'],b['z42'],center)
            def count(x):
                return int((x&keep).sum())
            r=dict(mode=m,pair=k,layer=st,beyond=count(b['cross'+m]),
                   lost=count(delta>1.e-8),gained=count(delta< -1.e-8),
                   damage=float(np.maximum(0.,delta[keep]).sum()),
                   benefit=float(np.maximum(0.,-delta[keep]).sum()),
                   fine_offset=float(bias))
            if m=='raw':
                r.update(full=count(b['full']),constrained=count(b['good']),
                         n_shrunk=count(b['alpha']<=1.e-12),
                         sum_alpha=float(b['alpha'][keep].sum()),
                         sum_gain_img=float((b['loss0']-b['loss1'])[keep].sum()),
                         **{'shape'+str(n):count(b['shape']==n) for n in range(5)})
            if keep.any():
                r['debiased']=float(abs(err[keep]-bias).mean())
            rows.append(dict(**r,**measures))
    return rows

def main(base,e49,e51,run,dest):
    need(not dest.exists(),'fresh destination')
    need(signature(run)==load(run/'predictions.json')==load(REC/'E054/predictions.json'),'frozen')
    rows=[]
    for k in KEYS:
        b,fb=join(k,base,e49,e51,run)
        rows+=evaluate(k,b,fb)
        del b
        print('evaluated',k,flush=True)
    save(dest,dict(rows=rows))
if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('E042_LOCAL E049_TRAIN E051_TRAIN E054_TRAIN NEW_OUTPUT')
    main(*map(Path,sys.argv[1:]))
