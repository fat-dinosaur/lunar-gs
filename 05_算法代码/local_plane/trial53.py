"""E053 lock image evidence and deterministic routing rules before scoring."""
import argparse,time,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from trial51 import (HERE,ROOT,REC,KEYS,TOPS,sha,need,load,save,inputs,Matcher)
from switch53 import (MODES,Supports,quadrant_count,local,evidence,routing,movement)

def signature(folder):
    cfg=load(folder/'settings.json')
    need(list(MODES)==cfg['modes'] and all(sha(ROOT/k)==h for k,h in cfg['code'].items()),'inputs')
    results={}
    for key in KEYS:
        for top in TOPS:
            tag=f'{key}_{top}'
            d=load(folder/(tag+'.json'))
            need(d['key']==key and d['y']==top and
                 d['sha256']==sha(folder/(tag+'.npz')),'changed predictions')
            results[tag]=d
    return dict(settings=cfg,blocks=results)

def view(b,c,key):
    sys.path.insert(0,str(HERE.parent/'polar'))
    from stereo import predict,gray8
    p,v,fb,d=inputs(b,c,key,'sgbm')
    _,_,_,z=inputs(b,c,key,'photo')
    need(np.array_equal(np.isfinite(d),np.isfinite(z)),'same coverage')
    with np.load(b/'inputs'/(key+'.npz'),allow_pickle=False) as a:
        left,right=gray8(a['left']),gray8(a['right'])
    with np.load(c/(key+'.npz'),allow_pickle=False) as a:
        anchor,r=a['anchor'].astype(bool),a['radius_px'].astype(int)
    rev=np.fliplr(predict(np.fliplr(right),np.fliplr(left),np.fliplr(v[1]),np.fliplr(v[0]),fb)[0])
    return p,v,d,z,rev,anchor,r,Supports(anchor,d)

def forecast(match,pool,k,observed,t,dest):
    p,v,d,z,rev,anchor,r,tree=observed
    sl=slice(t,t+96)
    active=np.isfinite(d[sl])&v[0,sl]
    active[:16]=False
    active[80:]=False
    y,x=np.nonzero(active)
    y=y+t
    im=p[:,sl].astype(float)
    mask=v[:,sl].astype('uint8')
    futures=[pool.submit(match.fit,im,init[sl],mask,active,'P','C',radius,True,.8,10)
             for init in (d,z) for radius in (2,3)]
    d0,d1=d[y,x],z[y,x]
    quad=quadrant_count(anchor,y,x,r[y,x])
    counts=tree.counts(y,x,d0,d1,abs(d0-d1)>1.5)
    def route(j,a):
        return (a,*local(a,futures[2*j].result(),futures[2*j+1].result()))
    e=evidence(route(0,d0),route(1,d1),rev,(y,x),quad,counts)
    masks,signals=routing(e)
    need(set(masks)==set(MODES),'modes')
    stats={}
    for m in MODES:
        sel=masks[m]
        jump=movement(e,m,sel)
        need(sel.dtype==bool and jump.shape==d0.shape and (abs(jump)<=.80000001).all(),'output')
        stats[m]=[int(sel.sum()),int(np.count_nonzero(jump))]
    path=dest/f'{k}_{t}.npz'
    np.savez(path,**e)
    save(path.with_suffix('.json'),dict(key=k,y=t,n=len(x),sha256=sha(path),
         counts=stats,signals={i:int(val.sum()) for i,val in signals.items()}))

def run(a):
    import cv2,scipy
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    d=a.out
    files=[HERE/f for f in ('plane.cpp','plane.py','build.ps1','trial51.py','switch53.py',
                             'trial53.py','check53.py')]
    files+=[HERE.parent/'stereo_gs/lock49.py',REC/'E044/predictions.json']
    files+=[HERE.parent/'polar'/f for f in ('stereo.py','geometry.py','fetch.py')]
    cfg=dict(code={f.relative_to(ROOT).as_posix():sha(f) for f in files},library=sha(a.lib),
             python=sys.version,numpy=np.__version__,scipy=scipy.__version__,cv=cv2.__version__,
             modes=list(MODES),radius=[2,3],budget=.8)
    need(cfg['library']==load(REC/'E051/predictions.json')['settings']['library'],'library')
    if a.resume:
        need(load(d/'settings.json')==cfg,'resume settings')
    else:
        d.mkdir(parents=True)
        save(d/'settings.json',cfg)
    match=Matcher(a.lib)
    with ThreadPoolExecutor(max_workers=a.threads) as pool:
        for k in KEYS:
            observed=view(a.base,a.photo,k)
            for y in TOPS:
                t0=time.perf_counter()
                f=d/f'{k}_{y}.json'
                if a.resume and f.exists():
                    need(sha(f.with_suffix('.npz'))==load(f)['sha256'],'resume')
                    continue
                forecast(match,pool,k,observed,y,d)
                print(k,y,round(time.perf_counter()-t0,2),'s',flush=True)
            del observed
    need(not (d/'predictions.json').exists(),'already frozen')
    save(d/'predictions.json',signature(d))
    print('locked',sha(d/'predictions.json'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for field in ('lib','base','photo','out'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--threads',type=int,default=2,choices=range(1,5))
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args())
