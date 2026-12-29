"""E054 single-pair prediction. No reference input or evaluation mask."""
import argparse,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from trial51 import HERE,ROOT,REC,TOPS,KEYS,need,load,save,sha,inputs
from surface54 import Fitter,FIELDS,ARMS,bank
from read54 import actual_geometry,reads,MODES,SRC

def signature(run):
    cfg=load(run/'settings.json')
    need(cfg['modes']==list(MODES) and cfg['fields']==list(FIELDS) and
         all(sha(ROOT/k)==v for k,v in cfg['code'].items()),'settings')
    blocks={}
    for key in KEYS:
        for y in TOPS:
            tag=f'{key}_{y}'
            state=load(run/(tag+'.json'))
            need(key==state['key'] and y==state['y'] and
                 sha(run/(tag+'.npz'))==state['fields'] and
                 sha(run/(tag+'_out.npz'))==state['output'],'lock')
            blocks[tag]=state
    return dict(settings=cfg,blocks=blocks)

def fit_parts(fitter,p,d,v,active,threads,pool):
    h=active.shape[0]
    # Slabs share the original arrays and only partition the queried pixels.
    jobs=[]
    for s in np.array_split(np.arange(h),threads):
        q=active.copy()
        q[:s[0]]=False
        q[s[-1]+1:]=False
        jobs.append(pool.submit(fitter.fit,p,d,v,q))
    return np.concatenate([j.result() for j in jobs],axis=0)

def compute(cfg):
    run=cfg.out
    code=[HERE/x for x in ('plane.cpp','surface54.cpp','build54.ps1','surface54.py','check54.py',
                           'trial51.py','trial54.py','read54.py','check_read54.py','plane.py')]
    code+=[SRC/'terrain_splat'/x for x in ('surfel.py','tangent.py','__init__.py','consensus.py')]
    code+=[HERE.parent/'stereo_gs/lock49.py',REC/'E044/predictions.json']
    meta=dict(code={x.relative_to(ROOT).as_posix():sha(x) for x in code},binary=sha(cfg.lib),
              numpy=np.__version__,python=sys.version,fields=list(FIELDS),arms=list(ARMS),
              modes=list(MODES),precision=bank()[1].tolist())
    if cfg.resume:
        need(load(run/'settings.json')==meta,'resume settings')
    else:
        run.mkdir(parents=True)
        save(run/'settings.json',meta)
    matcher=Fitter(cfg.lib)
    with ThreadPoolExecutor(max_workers=cfg.threads) as pool:
        for key in KEYS:
            p,v,fb,d=inputs(cfg.base,None,key,'sgbm')
            with np.load(cfg.base/'inputs'/(key+'.npz'),allow_pickle=False) as a:
                K=a['K']
                cam=dict(fx=float(K[0,0]),fy=float(K[1,1]),cx=float(K[0,2]),cy=float(K[1,2]),
                         baseline=float(a['baseline_m']))
            for top in TOPS:
                t=time.perf_counter()
                tag=f'{key}_{top}'
                paper,geo,out=(run/(tag+x) for x in ('.json','.npz','_out.npz'))
                if cfg.resume and paper.exists():
                    state=load(paper)
                    need(sha(geo)==state['fields'] and sha(out)==state['output'],'resume fields')
                    continue
                sl=slice(top,top+96)
                mask=v[0,sl]&np.isfinite(d[sl])
                query=mask.copy()
                query[:16]=False
                query[80:]=False
                fits=fit_parts(matcher,p[:,sl].astype(float),d[sl],v[:,sl].astype('uint8'),
                               mask,cfg.threads,pool)
                pred=reads(d[sl],fits,mask,query)
                geom=actual_geometry(d[sl],fits[:,1],mask,top,cam)
                np.savez(geo,fit=fits,active=mask,**geom)
                np.savez(out,**pred)
                stat=dict(key=key,y=top,cam=cam,n=int(mask.sum()),queries=int(query.sum()),
                          fields=sha(geo),output=sha(out),shapes=np.bincount(
                              fits[:,1,5].astype(int),minlength=5).tolist(),
                          max_ess_gap=float(abs(fits[:,:,4]-fits[:,:1,4]).max()),
                          incomplete=int(np.sum(fits[:,0,15]!=49)),
                          invalid=np.sum(fits[:,:,14]!=0,axis=0).tolist())
                save(paper,stat)
                print(tag,len(fits),round(time.perf_counter()-t,2),'s',flush=True)
                del fits,pred,geom
    need(not (run/'predictions.json').exists(),'already frozen')
    save(run/'predictions.json',signature(run))
    print('locked',sha(run/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lib','base','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--threads',type=int,choices=(1,2,3,4),default=2)
    p.add_argument('--resume',action='store_true')
    compute(p.parse_args())
