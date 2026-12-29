"""Predict from images and previously locked image-side fields only. No region labels."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
from trial57 import ROOT,REC,TOPS,HERE,KEYS,need,load,save,sha,inputs,relative,camera_from_a,calibrate
from transfer58 import Transfer,sensor,PROPOSALS,STATS,SCORES

def signature(run):
    cfg=load(run/'settings.json')
    need(cfg['proposals']==list(PROPOSALS) and cfg['fields']==list(SCORES) and
         all(sha(ROOT/p)==h for p,h in cfg['code'].items()),'settings')
    blocks={}
    for k in KEYS:
        blocks[k]=load(run/(k+'.json'))
        need(blocks[k]['key']==k,'pair')
        for top in TOPS:
            tag=f'{k}_{top}'
            row=load(run/(tag+'.json'))
            need(row['key']==k and row['top']==top and row['sha256']==sha(run/(tag+'.npz')),'lock')
            blocks[tag]=row
    return dict(settings=cfg,blocks=blocks)

def compute(lib,base,e57,run,resume):
    paths=[HERE/x for x in ('trial57.py','patch57.py','transfer58.py','transfer58.cpp',
                            'trial58.py','build58.ps1','check58.py')]
    paths += [HERE.parent/'local_plane'/x for x in ('trial51.py','plane.py')]
    paths += [REC.parent/'reviews/R264/camera.py',HERE.parent/'stereo_gs/lock49.py']
    paths += [REC/p for p in ('E042/poses.json','E044/predictions.json','E057/predictions.json')]
    cfg=dict(code={p.relative_to(ROOT).as_posix():sha(p) for p in paths},py=sys.version,
             numpy=np.__version__,native=sha(lib),fields=list(SCORES),proposals=list(PROPOSALS))
    if resume:
        need(load(run/'settings.json')==cfg,'settings changed')
    else:
        run.mkdir(parents=True)
        save(run/'settings.json',cfg)
    need(not (run/'predictions.json').exists(),'already complete')
    old=load(REC/'E057/predictions.json')['blocks']
    poses=load(REC/'E042/poses.json')
    engine=Transfer(lib)
    for key in KEYS:
        t=time.perf_counter()
        station,lamp=key.split('_')
        other='B' if station=='A' else 'A'
        partner=other+'_'+lamp
        p,v,fb,d=inputs(base,None,key,'sgbm')
        q,b,fb2,dd=inputs(base,None,partner,'sgbm')
        k,baseline=calibrate(base,key)
        kk,bl2=calibrate(base,partner)
        need(np.array_equal(k,kk) and fb==fb2 and baseline==bl2 and k[0,0]==k[1,1] and
             k[0,1]==k[1,0]==0 and np.array_equal(k[2],[0.,0.,1.]),'calibration')
        label='30' if lamp=='270' else '270'
        def cam(z):
            return camera_from_a(poses,z,'L',label,baseline)
        s=cam(station)
        o=cam(other)
        source=sensor(p,v)
        donor=sensor(q,b)
        target,stats=engine.project(donor,dd,k,fb,relative(o,s))
        pose=relative(s,o)
        for top in TOPS:
            tag=f'{key}_{top}'
            meta,path=run/(tag+'.json'),run/(tag+'.npz')
            if resume and meta.exists():
                need(sha(path)==load(meta)['sha256'],'partial')
                continue
            fp=e57/(tag+'.npz')
            need(sha(fp)==old[tag]['sha256'],'E057')
            with np.load(fp,allow_pickle=False) as a:
                ids=a['ids']
                state=a['state'][:,:2]
                base_d=a['d'][:,:2]
            y,x=np.divmod(ids,d.shape[1])
            y+=top
            live=np.isfinite(d[top:top+96])
            live[:16]=False
            live[80:]=False
            need(np.array_equal(ids,np.flatnonzero(live)) and np.array_equal(base_d[:,0],d[y,x]),'locations')
            query=y*d.shape[1]+x
            all_d=np.column_stack((base_d,target[:,y,x].T))
            signals=np.stack([engine.score(source,donor,query,col,k,baseline,pose) for col in all_d.T],axis=1)
            np.savez(path,ids=ids,d=all_d,state=state,measure=signals)
            new=v[0,top+16:top+80]&~live[16:80]
            hits=(target[:,top+16:top+80]>0)&new[None]
            save(meta,dict(key=key,top=top,n=len(ids),missing=int(new.sum()),sha256=sha(path),
                           on_missing=dict(zip(PROPOSALS,map(int,hits.sum((1,2)))))))
        save(run/(key+'.json'),dict(key=key,donor=partner,pose_B=label,stats=stats))
        print(key,stats,round(time.perf_counter()-t,2),'s',flush=True)
        del target
    save(run/'predictions.json',signature(run))
    print('locked',sha(run/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lib','base','e57','run'):
        p.add_argument(k,type=Path)
    p.add_argument('--resume',action='store_true')
    compute(**vars(p.parse_args()))
