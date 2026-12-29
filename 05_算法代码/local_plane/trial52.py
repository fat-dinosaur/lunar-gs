"""E052. Lock the full strip predictions before reference join."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,time
import numpy as np
from bounded import Limited,assemble,MODES,PACKAGE
from trial51 import HERE,ROOT,KEYS,TOPS,REC,load,save,need,sha,inputs

def signature(path):
    s=load(path/'settings.json')
    need(s['modes']==list(MODES) and all(sha(ROOT/k)==h for k,h in s['code'].items()),'source')
    blocks={}
    for key in KEYS:
        for top in TOPS:
            name=f'{key}_{top}'
            stat=load(path/(name+'.json'))
            need(stat['key']==key and stat['top']==top and
                 stat['sha256']==sha(path/(name+'.npz')),'block')
            blocks[name]=stat
    return dict(settings=s,blocks=blocks)

def predict(a):
    dest=a.out
    files=[HERE/f for f in ('plane.cpp','bounded.cpp','bounded.py','build52.ps1','trial51.py',
                             'trial52.py','plane.py','check52.py')]
    files+=[HERE.parent/'stereo_gs/lock49.py',PACKAGE/'terrain_splat/protection.py',
            PACKAGE/'terrain_splat/__init__.py',REC/'E044/predictions.json']
    meta=dict(modes=list(MODES),python=sys.version,numpy=np.__version__,binary=sha(a.lib),
              code={p.relative_to(ROOT).as_posix():sha(p) for p in files})
    if a.resume:
        need(meta==load(dest/'settings.json'),'changed configuration')
    else:
        dest.mkdir(parents=True)
        save(dest/'settings.json',meta)
    lib=Limited(a.lib)
    with ThreadPoolExecutor(max_workers=a.threads) as pool:
        for ki,k in enumerate(KEYS):
            photo,valid,fb,d=inputs(a.base,None,k,'sgbm')
            for j,top in enumerate(TOPS):
                t=time.perf_counter()
                name=f'{k}_{top}'
                target=dest/(name+'.npz')
                stat=dest/(name+'.json')
                if a.resume and stat.is_file():
                    need(load(stat)['sha256']==sha(target),'modified')
                    continue
                sl=slice(top,top+96)
                x=photo[:,sl].astype(float)
                v=valid[:,sl].astype('uint8')
                d0=d[sl]
                q=np.isfinite(d0)&(v[0]>0)
                q[:16]=False
                q[80:]=False
                jobs={r:pool.submit(lib.patch,x,d0,v,q,r) for r in 'ABCD'}
                jobs['small']=pool.submit(lib.patch,x,d0,v,q,'B',2)
                fits={m:f.result() for m,f in jobs.items()}
                results=assemble(d0[q],fb,fits,52000+len(TOPS)*ki+j)
                np.savez(target,**results)
                save(stat,dict(key=k,top=top,fb=fb,n=int(q.sum()),sha256=sha(target),
                     count={m:int(np.count_nonzero(results[m])) for m in MODES}))
                print(name,round(time.perf_counter()-t,2),'s',flush=True)
    need(not (dest/'predictions.json').exists(),'already locked')
    save(dest/'predictions.json',signature(dest))
    print(sha(dest/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lib','base','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--threads',type=int,choices=(1,2,3),default=1)
    p.add_argument('--resume',action='store_true')
    predict(p.parse_args())
