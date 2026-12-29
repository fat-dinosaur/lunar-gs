"""E052 assessment: unconditional paired measures and conditional interval failures."""
from pathlib import Path
import sys
import numpy as np
from trial52 import signature,MODES
from trial51 import inputs,TOPS,REC,KEYS,load,save,need
from score49 import masks,metrics,borders,opened

def assess(key,base,e49,run):
    station=key[0]
    source=load(REC/'E044/predictions.json')['views'][key]
    with opened(base/'eval'/(station+'.npz'),load(REC/'E042/scores.json')[station]['reference_sha256']) as a:
        q=a['q'].astype(bool)
        z=a['depth_m'].astype(float)
        dg=a['disparity_px'].astype(float)
    border=borders(z,q)
    with opened(base/'run/predictions'/(key+'.npz'),source['sgbm_sha256']) as a:
        z42=a['depth_m'].astype(float)
    _,valid,fb,d42=inputs(base/'run',None,key,'sgbm')
    locked=load(REC/'E049/predictions.json')['blocks']
    bins=[]
    for top in TOPS:
        sl=slice(top,top+96)
        name=f'{key}_sgbm_{top}'
        with opened(e49/name/'init.npz',locked[name]['files']['init.npz']) as a:
            mask=a['mask'].astype(bool)
            need(np.array_equal(mask,np.isfinite(d42[sl])&valid[0,sl]),'support')
            live=mask.copy()
            live[:16]=False
            live[80:]=False
            score=live&q[sl]
            raw=a['raw'][score[mask]].astype(float)
        d=d42[sl][score]
        b=dict(raw=raw,start=d,truth=z[sl][score],dref=dg[sl][score],border=border[sl][score],
               d42=d,z42=z42[sl][score],exact=fb/d)
        with np.load(run/f'{key}_{top}.npz',allow_pickle=False) as a:
            need(len(a['S'])==int(live.sum()) and
                 np.count_nonzero(a['S'])==np.count_nonzero(a['R']),'sham')
            for m in MODES:
                step=a[m][score[live]]
                need((abs(step)<.80000001).all(),'budget')
                b[m]=np.where(step==0,raw,fb/(d+step))
                b[m+'_moved']=(step!=0)
                b[m+'_step']=abs(step)
                if m in 'SUV':
                    for name in ('lo','hi','ok'):
                        tag=m+'_'+name
                        b[tag]=a[tag][score[live]]
                    l,h,ok=(b[m+'_'+nm] for nm in ('lo','hi','ok'))
                    need(np.all(l<=h) and np.all(ok|(step==0)),'interval')
                    final=fb/(d+step)
                    for point in (l,h):
                        need(np.all(abs(final-point)<=abs(b['exact']-point)+1e-10),'regret')
                    b[m+'_hit']=ok&(b['truth']>=l)&(b['truth']<=h)
                    b[m+'_worse']=abs(final-b['truth'])>abs(b['exact']-b['truth'])+1e-10
                    need(not (b[m+'_hit']&b[m+'_worse']).any(),'failure inside interval')
                if m in 'ABCD':
                    b[m+'_edge']=a[m+'_edge'][score[live]]>0
        bins.append(b)
    d={k:np.concatenate([a[k] for a in bins]) for k in bins[0]}
    allmask=np.ones(len(d['raw']),bool)
    regions=masks(d,allmask)
    rows=[]
    def count(s):
        return int(np.count_nonzero(s))
    for m in MODES:
        pred=d[m]
        delta=abs(pred-d['truth'])-abs(d['raw']-d['truth'])
        moved=d[m+'_moved']
        tail=np.maximum(abs(pred-d['truth'])-1.,0.)
        base_tail=np.maximum(abs(d['raw']-d['truth'])-1.,0.)
        for layer,mask in regions.items():
            r=metrics(pred,d['truth'],d['dref'],fb,mask,d['raw'],d['z42'],pred)
            moved_here=moved&mask
            e=dict(moved=count(moved_here),sum_step=float(d[m+'_step'][mask].sum()),
                   worse=count(mask&(delta>1.e-8)),sum_extra=float((tail[mask]-base_tail[mask]).sum()),
                   absolute_damage=float(np.maximum(0,delta[mask]).sum()),
                   absolute_gain=float(np.maximum(0,-delta[mask]).sum()))
            if m in 'SUV':
                ok=mask&d[m+'_ok']
                hit=d[m+'_hit']
                e.update(eligible=count(ok),covered=count(ok&hit),
                         covered_moved=count(moved_here&hit),
                         worse_exact=count(mask&d[m+'_worse']),
                         violation=count(mask&d[m+'_worse']&hit))
            if m in 'ABCD':
                e.update(limited=count(mask&d[m+'_edge']))
            rows.append(dict(pair=key,mode=m,layer=layer,**r,**e))
    return rows

def main(base,e49,run,out):
    need(not out.exists(),'fresh output')
    need(signature(run)==load(REC/'E052/predictions.json'),'different forecasts')
    rows=[]
    for key in KEYS:
        rows+=assess(key,base,e49,run)
        print('checked',key,flush=True)
    save(out,dict(rows=rows,numpy=np.__version__))

if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('E042_LOCAL E049_TRAIN E052_TRAIN NEW_OUTPUT')
    main(*map(Path,sys.argv[1:]))
