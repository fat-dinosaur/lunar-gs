"""Only this separate stage joins the frozen E055 predictions to the T11 scan."""
from pathlib import Path
import sys
import numpy as np
from trial54 import signature as base_signature
from trial55 import signature
from trial51 import REC,KEYS,TOPS,need,load,save,inputs
from read55 import MODES,NEW,OLD,MID,STEP
from score49 import borders,groups,masks,metrics,opened

def join(k,base,e49,e51,e54,run):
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
        b=dict(truth=t,dref=ref_d[s][scored],z42=z42[s][scored],start=start,d42=start,
               raw=raw,border=border[s][scored])
        with np.load(e54/f'{k}_{y}_out.npz',allow_pickle=False) as a:
            pred={m:a[m][scored[test]] for m in OLD}
            need(np.array_equal(pred['IP'],pc) and np.array_equal(pred['raw'],start),
                 'baseline')
        with np.load(run/f'{k}_{y}.npz',allow_pickle=False) as a:
            sl=scored[test]
            pred.update({m:a[m][sl] for m in NEW})
            ids=a['source_ids'][sl]
            p=a['candidates'][sl]
            gates=a['eligible'][sl]
            z=a['old_disparity'][sl]
            w=a['weights'][sl]
            b.update({m:a[m][sl] for m in ('large','switched','gathered')})
            live=ids>=0
            need(np.array_equal(a['support_count'][sl],live.sum(axis=1)) and
                 np.array_equal(live,w>0) and gates[:,MID].all() and not (gates&~live).any(),
                 'valid coverage')
        loc=np.flatnonzero(active)
        here=loc[ids[:,MID]]
        actual=here[:,None]+STEP[:,0]+STEP[:,1]*active.shape[1]
        need(np.array_equal(here,np.flatnonzero(scored)) and
             np.array_equal(actual[live],loc[ids[live]]) and
             np.array_equal(d0[s][active][ids[live]],z[live]) and
             np.array_equal(p[:,MID],pred['IQ']),'location')
        need(np.allclose((p*w).sum(axis=1)/w.sum(axis=1),pred['IW'],rtol=2.e-14,atol=1.e-13),
             'spatial agreement')
        ref=q[s][active]
        status=groups(d0[s][active],z42[s][active],ref_d[s][active],truth[s][active])
        neighbor=ref[ids]&live
        at_fine=neighbor&(status[ids]==0)
        valid_scored=test[active][ids]&neighbor
        b['clean']=at_fine.all(axis=1)
        b['reach']=at_fine.any(axis=1)
        b['reach_in']=(at_fine&valid_scored).any(axis=1)
        b['open']=((~neighbor)&live).any(axis=1)
        b['buffer']=((~valid_scored)&live).any(axis=1)
        b['single']=live.sum(axis=1)==1
        b['elevated']=(abs(pred['IW']-start)>.80000001)
        # Positive axial depths are monotone in disparity. Score the actual
        # finite grid, then the continuous hulls. Tiny rounding effects possible
        # at an exact fallback because the historical raw depth is float32.
        errs=np.where(live,abs(np.where(p==start[:,None],raw[:,None],fb/p)-t[:,None]),np.inf)
        pred['O9']=p[np.arange(len(t)),np.argmin(errs,axis=1)]
        for key,allow in [('OG',gates),('OA',live)]:
            lo=np.where(allow,p,np.inf).min(axis=1)
            hi=np.where(allow,p,-np.inf).max(axis=1)
            pred[key]=np.clip(fb/t,lo,hi)
        for m,d in pred.items():
            need(np.all(np.isfinite(d)&(d>0)),'positive')
            b['pred'+m]=np.where(d==start,raw,fb/d)
            b['cross'+m]=abs(d-start)>.80000001
        need(np.array_equal(pred['N'][~b['switched']],pred['G'][~b['switched']]),
             'unswitched')
        for m in ('O9','OG','G','N','J','M','F','U','V','Y','IW','IQ'):
            need((abs(b['predOA']-t)<=abs(b['pred'+m]-t)+1.e-5).all(),'oracle hull')
        for m in ('IQ','Y','M'):
            need((abs(b['predO9']-t)<=abs(b['pred'+m]-t)+1.e-10).all(),'oracle finite')
        need((abs(b['predOG']-t)<=abs(b['predG']-t)+1.e-5).all(),'oracle gate')
        bins.append(b)
    return {tag:np.concatenate([b[tag] for b in bins]) for tag in bins[0]},fb

GROUPS=('all','fine','mid','gross','jump','smooth','unknown','clean','large_fine','flip',
        'flip_fine','flip_gross','iw_beyond')
EXTRA=('beyond','lost','gained','damage','benefit','changed','large','switched',
       'reach','reach_in','buffer','open','gathered','single')

def evaluate(k,b,fb):
    masks0=masks(b,np.ones(len(b['raw']),bool))
    fine=masks0['fine']
    flip=b['switched']
    masks0.update(clean=b['clean'],large_fine=b['large']&fine,flip=flip,flip_fine=flip&fine,
                  flip_gross=flip&masks0['gross'],iw_beyond=fine&b['elevated'])
    need(not (b['clean']&~fine).any(),'definition')
    rows=[]
    for m in MODES:
        z=b['pred'+m]
        t=b['truth']
        err=z-t
        bias=np.median(err[fine])
        delta=abs(err)-abs(b['raw']-t)
        for st in GROUPS:
            keep=masks0[st]
            measures=metrics(z,t,b['dref'],fb,keep,b['raw'],b['z42'],b['predIQ'])
            def count(x):
                return int((x&keep).sum())
            r=dict(mode=m,pair=k,layer=st,beyond=count(b['cross'+m]),
                   lost=count(delta>1.e-8),gained=count(delta< -1.e-8),
                   damage=float(np.maximum(0.,delta[keep]).sum()),
                   benefit=float(np.maximum(0.,-delta[keep]).sum()),
                   changed=count(abs(z-b['predG'])>1.e-9),fine_offset=float(bias))
            if m=='raw':
                r.update({a:count(b[a]) for a in EXTRA[6:]})
            if keep.any():
                r['debiased']=float(abs(err[keep]-bias).mean())
            rows.append(dict(**r,**measures))
    return rows

def main(base,e49,e51,e54,run,dest):
    need(not dest.exists(),'fresh destination')
    need(base_signature(e54)==load(REC/'E054/predictions.json'),'old lock')
    need(signature(run)==load(run/'predictions.json')==load(REC/'E055/predictions.json'),'lock')
    rows=[]
    for k in KEYS:
        b,fb=join(k,base,e49,e51,e54,run)
        rows+=evaluate(k,b,fb)
        del b
        print('evaluated',k,flush=True)
    save(dest,dict(rows=rows))

if __name__=='__main__':
    if len(sys.argv)!=7:
        raise SystemExit('E042_LOCAL E049_TRAIN E051_TRAIN E054_TRAIN E055_TRAIN NEW_OUTPUT')
    main(*map(Path,sys.argv[1:]))
