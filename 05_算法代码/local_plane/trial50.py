"""E050 controlled comparison. CPU, no access to a scan or reserved data."""
from pathlib import Path
from itertools import product
import argparse,sys,hashlib,json,time
import numpy as np
import scipy
from plane import Matcher
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'stereo_gs'))
from scene41 import K,stereo,masks,r2,surface,train_targets
CASES=((0.,-.6),(0.,0.),(0.,.6),(1.2,.6),(1.2,1.2),(1.2,1.8))
MODES=[x+y+'7' for x,y in product('PDU','FBC')]+['PC3','PC11','PC7L']
SEEDS=list(range(47001,47013))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n','utf8',newline='\n')

def evaluate(pred,z0,amp,roi):
    u,v=K.grid()
    truth=surface(u,v,amp)[roi]
    z=K.fx*K.base/pred['d']
    st=z0[roi]
    m=masks()
    dom=dict(grid=np.ones_like(z,bool),inside=r2(u,v)[roi]<=1,outer=r2(u,v)[roi]>1.35**2)
    assert len(z)==6400 and dom['inside'].sum()==812
    out={}
    for name,q in dom.items():
        out['mae_'+name]=float(abs(z[q]-truth[q]).mean())
        out['start_'+name]=float(abs(st[q]-truth[q]).mean())
        out['bias_'+name]=float((z[q]-truth[q]).mean())
        out['movement_'+name]=float(abs(z[q]-st[q]).mean())
    def amplitude(x):
        return float(x[m['core'][roi]].mean()-x[m['rim'][roi]].mean())
    out['target']=amplitude(truth)
    out['center_depth']=amplitude(z)
    out['center_error']=abs(out['target']-out['center_depth'])
    for f in ('before','after','accept','attempt','samples'):
        out[f]=float(pred[f].mean())
    out['declined']=int((pred['after']<pred['before']).sum())
    out['skip_support']=int((pred['skip']==1).sum())
    out['skip_contrast']=int((pred['skip']==2).sum())
    out['any_clip']=int((pred['clipped']>0).sum())
    out['at_limit']=int((pred['travel']>=1.6-1.e-7).sum())
    out['stationary']=int((abs(z-st)<1.e-8).sum())
    return out

def run(lib,dest,resume):
    m=Matcher(lib)
    files=[HERE/f for f in ('plane.cpp','plane.py','build.ps1','check_plane.py','trial50.py')]
    files+=[HERE.parent/'stereo_gs/scene41.py']
    meta=dict(modes=MODES,seeds=SEEDS,cases=list(map(list,CASES)),steps=10,budget=1.6,
              python=sys.version,numpy=np.__version__,scipy=scipy.__version__,binary_sha256=sha(lib),
              code={p.relative_to(ROOT).as_posix():sha(p) for p in files})
    if resume:
        if meta!=json.loads((dest/'settings.json').read_text('utf8')):
            raise ValueError('changed configuration')
    else:
        dest.mkdir(parents=True)
        save(dest/'settings.json',meta)
    q=masks()['grid']
    valid=train_targets()
    u,v=K.grid()
    for seed in SEEDS:
        start=time.perf_counter()
        for j,(amp,init) in enumerate(CASES):
            folder=dest/f'{seed}_{j}'
            if resume and (folder/'rows.json').is_file():
                old=json.loads((folder/'rows.json').read_text('utf8'))
                if [r['mode'] for r in old]!=MODES or not all(sha(folder/(r['mode']+'.npz'))==
                                                               r['state_sha256'] for r in old):
                    raise ValueError('bad resume')
                continue
            folder.mkdir(exist_ok=resume)
            z0=surface(u,v,init)
            d0=K.fx*K.base/z0
            photo=stereo(seed,amp)
            rows=[]
            for mode in MODES:
                pred=m.fit(photo,d0,valid,q,mode[0],mode[1],int(mode[2:].rstrip('L'))//2,
                           not mode.endswith('L'))
                f=folder/(mode+'.npz')
                np.savez(f,**pred)
                rows.append(dict(seed=seed,case=j,mode=mode,**evaluate(pred,z0,amp,q),
                                 state_sha256=sha(f)))
            save(folder/'tmp.json',rows)
            (folder/'tmp.json').replace(folder/'rows.json')
        print(seed,round(time.perf_counter()-start,2),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('library',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--resume',action='store_true')
    cfg=p.parse_args()
    run(cfg.library,cfg.out,cfg.resume)
