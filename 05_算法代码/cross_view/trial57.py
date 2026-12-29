"""E057. Freeze image-only decisions before opening the reference."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
from patch57 import Match,FIELDS,STATES,POOLS,predict

HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'local_plane'))
from trial51 import ROOT,REC,TOPS,need,load,save,sha,inputs
sys.path.insert(1,str(REC.parent/'reviews/R264'))
from camera import camera_from_a,relative

KEYS=('A_30','A_270','B_30','B_270')
def calibrate(base,key):
    with np.load(base/'inputs'/(key+'.npz'),allow_pickle=False) as f:
        return f['K'].astype(float),float(f['baseline_m'])

def signature(run):
    cfg=load(run/'settings.json')
    need(cfg['pools']==list(POOLS) and cfg['fields']==list(FIELDS)
         and all(sha(ROOT/p)==h for p,h in cfg['code'].items()),'configuration')
    blocks={}
    for k in KEYS:
        for top in TOPS:
            tag=f'{k}_{top}'
            row=load(run/(tag+'.json'))
            need(row['key']==k and row['top']==top and row['sha256']==sha(run/(tag+'.npz')),'lock')
            blocks[tag]=row
    return dict(blocks=blocks,settings=cfg)

def compute(lib,base,photo,e56,run,resume):
    ref=load(REC/'E056/predictions.json')
    poses=load(REC/'E042/poses.json')
    paths=[HERE/p for p in ('trial57.py','patch57.py','patch57.cpp','check57.py','build57.ps1')]
    paths += [HERE.parent/'local_plane'/p for p in ('trial51.py','plane.py')]
    paths += [REC.parent/'reviews/R264/camera.py',HERE.parent/'stereo_gs/lock49.py']
    paths += [REC/p for p in ('E042/poses.json','E044/predictions.json','E056/predictions.json')]
    cfg=dict(code={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
             py=sys.version,numpy=np.__version__,dll=sha(lib),pools=list(POOLS),keys=list(KEYS),
             states=list(STATES),fields=list(FIELDS),pair='opposite lamp pose, same lamp image')
    m=Match(lib)
    if not resume:
        run.mkdir(parents=True)
        save(run/'settings.json',cfg)
    else:
        need(cfg==load(run/'settings.json'),'configuration changed')
    need(not (run/'predictions.json').exists(),'complete')
    for key in KEYS:
        station,lamp=key.split('_')
        other='B' if station=='A' else 'A'
        partner=other+'_'+lamp
        p,a,fb,d=inputs(base,None,key,'sgbm')
        dp=inputs(base,photo,key,'photo')[3]
        q,b,fb2,di=inputs(base,None,partner,'sgbm')
        k,baseline=calibrate(base,key)
        kk,bl2=calibrate(base,partner)
        need(np.array_equal(k,kk) and fb==fb2 and baseline==bl2 and
             np.array_equal(k[2],[0.,0.,1.]) and k[1,0]==k[0,1]==0,'calibration')
        label='30' if lamp=='270' else '270'
        def cam(z):
            return camera_from_a(poses,z,'L',label,baseline)
        pose=relative(cam(station),cam(other))
        source=p[0],a[0].view('uint8'),d,dp
        target=q[0],b,di
        for top in TOPS:
            tick=time.perf_counter()
            tag=f'{key}_{top}'
            meta,path=run/(tag+'.json'),run/(tag+'.npz')
            if resume and meta.exists():
                need(sha(path)==load(meta)['sha256'],'partial')
                continue
            old=e56/(tag+'.npz')
            need(ref['blocks'][tag]['output']==sha(old),'E056 mismatch')
            with np.load(old,allow_pickle=False) as f:
                ids=f['ids']
                peaks=f['T'][:,:2,0].astype(float)
            mask=np.isfinite(d[top:top+96])
            mask[:16]=False
            mask[80:]=False
            need(np.array_equal(ids,np.flatnonzero(mask)),'query set')
            out=predict(m,ids,top,peaks,source,target,k,fb,pose)
            np.savez(path,**out)
            present=out['d']>0
            need(np.array_equal(present,out['state']>0),'presence state')
            counts={name:[int(j) for j in np.bincount(col,minlength=len(STATES))]
                    for name,col in zip(('base',*POOLS),out['state'].T)}
            save(meta,dict(key=key,top=top,partner=partner,pose_B=label,
                           states=counts,n=len(ids),sha256=sha(path)))
            print(tag,len(ids),round(time.perf_counter()-tick,2),'s',flush=True)
    save(run/'predictions.json',signature(run))
    print('locked',sha(run/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lib','base','photo','e56','run'):
        p.add_argument(k,type=Path)
    p.add_argument('--resume',action='store_true')
    compute(**vars(p.parse_args()))
