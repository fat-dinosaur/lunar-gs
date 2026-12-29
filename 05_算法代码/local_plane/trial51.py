"""E051 predicts without receiving a scan, Q or a reference-derived mask."""
import argparse,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from plane import Matcher
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'stereo_gs'))
from lock49 import REC,INIT,KEYS,TOPS,sha,save,load,need

METHODS=('PC','PF','PB','DC','UC','PCL')

def inputs(folder,corrected,key,source):
    m=load(REC/'E044/predictions.json')['views'][key]
    name=key+'.npz'
    path=folder/'inputs'/name
    need(sha(path)==m['input_sha256'],'input')
    with np.load(path,allow_pickle=False) as a:
        photo=np.sqrt(np.stack([a['left'],a['right']]).astype(np.float32)/4095.)
        valid=np.stack([a['valid_left'],a['valid_right']]).astype(bool)
        fb=float(a['K'][0,0])*float(a['baseline_m'])
    pred=(folder/'predictions' if source=='sgbm' else corrected)/name
    need(sha(pred)==m['sgbm_sha256' if source=='sgbm' else 'prediction_sha256'],'initial')
    with np.load(pred,allow_pickle=False) as a:
        d=a['disparity_px'].astype(float)
    need(photo.shape==valid.shape==(2,1216,1936) and d.shape==(1216,1936),'shape')
    return photo,valid,fb,d

def fit(matcher,photo,initial,valid,q,mode):
    r=matcher.fit(photo,initial,valid,q,mode[0],mode[1],3,len(mode)==2,.8,10)
    step=r['d']-initial[q]
    need((abs(step)<.8000001).all(),'center shift')
    need(np.all(step[r['skip']>0]==0),'fallback')
    meta=dict(n=len(step),moved=int((step!=0).sum()),skipped=int((r['skip']>0).sum()),
              light=int((r['skip']==2).sum()),accepted=int((r['after']<r['before']).sum()),
              mean_abs_move=float(abs(step).mean()),max_abs_move=float(abs(step).max()))
    code=(r['skip'].astype('uint8')+4*(r['travel']>.799999).astype('uint8'))
    return mode,dict(d=r['d'],code=code),meta

def train(matcher,pool,base,corrected,key,source,dest,resume):
    photo,valid,fb,d=inputs(base,corrected,key,source)
    for top in TOPS:
        t0=time.perf_counter()
        tag=f'{key}_{source}_{top}'
        block=dest/tag
        if resume and (block/'done.json').exists():
            m=load(block/'done.json')
            need(all(sha(block/k)==h for k,h in m['files'].items()),'resume mismatch')
            continue
        block.mkdir(exist_ok=resume)
        sl=slice(top,top+96)
        p=photo[:,sl].astype(float)
        good=valid[:,sl].astype(np.uint8)
        initial=d[sl]
        q=np.isfinite(initial)&(good[0]>0)
        q[:16]=False
        q[80:]=False
        stats=dict(key=key,source=source,y=top,fb=fb,n=int(q.sum()),files={},methods={})
        jobs=[pool.submit(fit,matcher,p,initial,good,q,method) for method in METHODS]
        for job in jobs:
            mode,data,meta=job.result()
            f=block/(mode+'.npz')
            np.savez(f,**data)
            stats['files'][f.name]=sha(f)
            stats['methods'][mode]=meta
        save(block/'tmp.json',stats)
        (block/'tmp.json').replace(block/'done.json')
        print(tag,stats['n'],round(time.perf_counter()-t0,2),'s',flush=True)

def signature(dest):
    meta=load(dest/'settings.json')
    need(meta['modes']==list(METHODS) and meta['inputs']==sha(REC/'E044/predictions.json')
         and all(sha(ROOT/k)==v for k,v in meta['code'].items()),'changed settings')
    records={}
    for k in KEYS:
        for s in INIT:
            for top in TOPS:
                tag=f'{k}_{s}_{top}'
                folder=dest/tag
                log=load(folder/'done.json')
                need((k,s,top)==(log['key'],log['source'],log['y']),'case')
                need(set(log['files'])=={m+'.npz' for m in METHODS},'file set')
                need(all(sha(folder/j)==v for j,v in log['files'].items()),'prediction mismatch')
                records[tag]=dict(n=log['n'],digest=sha(folder/'done.json'),files=log['files'])
    return dict(settings=meta,records=records)

def run(cfg):
    dest=cfg.output
    files=[HERE/f for f in ('plane.cpp','plane.py','check_plane.py','build.ps1','trial51.py')]
    files+=[HERE.parent/'stereo_gs/lock49.py']
    meta=dict(python=sys.version,numpy=np.__version__,modes=list(METHODS),steps=10,budget=.8,
              code={f.relative_to(ROOT).as_posix():sha(f) for f in files},
              inputs=sha(REC/'E044/predictions.json'),library=sha(cfg.lib))
    if cfg.resume:
        need(load(dest/'settings.json')==meta,'settings')
    else:
        dest.mkdir(parents=True)
        save(dest/'settings.json',meta)
    match=Matcher(cfg.lib)
    with ThreadPoolExecutor(max_workers=cfg.threads) as pool:
        for key in KEYS:
            for source in INIT:
                train(match,pool,cfg.base,cfg.corrected,key,source,dest,cfg.resume)
    lock=signature(dest)
    need(not (dest/'predictions.json').exists(),'fresh lock required')
    save(dest/'predictions.json',lock)
    print('locked',sha(dest/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('lib','base','corrected','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--threads',type=int,choices=(1,2,3),default=1)
    run(p.parse_args())
