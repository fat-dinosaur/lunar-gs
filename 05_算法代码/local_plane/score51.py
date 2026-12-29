"""Score only committed E051 forecasts. E049 center identities are immutable."""
from pathlib import Path
import sys
import numpy as np
from trial51 import INIT, KEYS, TOPS, REC, METHODS, signature, load, save, sha, need, inputs
from score49 import opened, metrics, masks, borders, best

def score(key,source,base,corrected,e49,run):
    site=key[0]
    h=load(REC/'E042/scores.json')[site]['reference_sha256']
    with opened(base/'eval'/(site+'.npz'),h) as a:
        q=a['q'].astype(bool)
        truth=a['depth_m'].astype(float)
        dref=a['disparity_px'].astype(float)
    border=borders(truth,q)
    meta=load(REC/'E044/predictions.json')['views'][key]
    with opened(base/'run/predictions'/(key+'.npz'),meta['sgbm_sha256']) as a:
        z42=a['depth_m'].astype(float)
        d42=a['disparity_px'].astype(float)
    hashes=load(REC/'E049/predictions.json')['blocks']
    _,valid,fb,d=inputs(base/'run',corrected,key,source)
    parts=[]
    for top in TOPS:
        name=f'{key}_{source}_{top}'
        sl=slice(top,top+96)
        with opened(e49/name/'init.npz',hashes[name]['files']['init.npz']) as init:
            mask=init['mask'].astype(bool)
            need(np.array_equal(mask,valid[0,sl]&np.isfinite(d[sl])),'support')
            need(np.array_equal(init['start'],d[sl][mask].astype(np.float32)),'matching seed')
            live=mask.copy()
            live[:16]=False
            live[80:]=False
            scored=q[sl]&live
            raw=init['raw'][scored[mask]].astype(float)
            start=init['start'][scored[mask]].astype(float)
        data=dict(raw=raw,start=start,truth=truth[sl][scored],dref=dref[sl][scored],
                  z42=z42[sl][scored],d42=d42[sl][scored],border=border[sl][scored])
        lower=abs(best(fb,d[sl][scored],data['truth'])-data['truth'])
        for m in METHODS:
            with np.load(run/name/(m+'.npz'),allow_pickle=False) as a:
                need(a['d'].size==live.sum(),'forecast length')
                x=a['d'][q[sl][live]]
                c=a['code'][q[sl][live]]
            offset=x-d[sl][scored]
            ok=(c%4==0)
            need(np.all(ok|(offset==0)) and (abs(offset)<.800000001).all(),'fallback')
            data[m]=np.where(offset!=0,fb/x,raw)
            need((abs(data[m]-data['truth'])+1e-4>=lower).all(),'reachability')
            data[m+'_skip']=~ok
            data[m+'_stationary']=(offset==0)
            data[m+'_limit']=(c>=4)
        parts.append(data)
    d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    regions=masks(d,np.ones(len(d['raw']),bool))
    rows=[]
    for m in METHODS:
        for layer,a in regions.items():
            r=metrics(d[m],d['truth'],d['dref'],fb,a,d['raw'],d['z42'],d[m])
            counts={k:int(d[m+'_'+k][a].sum()) for k in ('skip','stationary','limit')}
            rows.append(dict(pair=key,init=source,mode=m,layer=layer,**counts,**r))
    return rows

def evaluate(base,corrected,e49,run,out):
    need(not out.exists(),'fresh output required')
    need(signature(run)==load(REC/'E051/predictions.json'),'unrecognized predictions')
    rows=[]
    for key in KEYS:
        for source in INIT:
            rows.extend(score(key,source,base,corrected,e49,run))
            print(key,source,flush=True)
    save(out,dict(rows=rows,numpy=np.__version__))

if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('E042_LOCAL E044_PREDICTIONS E049_TRAIN E051_TRAIN FRESH_FILE')
    evaluate(*map(Path,sys.argv[1:]))
