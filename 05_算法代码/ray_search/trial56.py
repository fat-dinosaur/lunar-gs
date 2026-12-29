"""E056. The scoring process is separate. Inputs contain neither scans nor their masks."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
from search56 import Search,proposals,COLUMNS,PEAKS,MODES,OFFSET,LOW,HIGH

HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'local_plane'))
from trial51 import ROOT,REC,TOPS,KEYS,need,load,save,sha,inputs

def signature(run):
    cfg=load(run/'settings.json')
    need(cfg['methods']==list(MODES) and cfg['peaks']==list(PEAKS)
         and all(sha(ROOT/f)==h for f,h in cfg['code'].items()),'frozen source')
    blocks={}
    for k in KEYS:
        for y in TOPS:
            tag=f'{k}_{y}'
            row=load(run/(tag+'.json'))
            need(row['key']==k and row['y']==y and row['output']==sha(run/(tag+'.npz')),'lock')
            blocks[tag]=row
    return dict(settings=cfg,blocks=blocks)

def compute(lib,base,run,resume):
    paths=[HERE/f for f in ('trial56.py','search56.py','search56.cpp','build56.ps1','check56.py')]
    paths+=[HERE.parent/'local_plane'/x for x in ('trial51.py','plane.py')]
    paths+=[HERE.parent/'stereo_gs/lock49.py',REC/'E044/predictions.json']
    cfg=dict(code={f.relative_to(ROOT).as_posix():sha(f) for f in paths},
             py=sys.version,numpy=np.__version__,native=sha(lib),methods=list(MODES),extra='XZ',
             peaks=list(PEAKS),fields=list(COLUMNS),negative_shift=OFFSET,search=[LOW,HIGH])
    engine=Search(lib)
    if resume:
        need(load(run/'settings.json')==cfg,'settings changed')
    else:
        run.mkdir(parents=True)
        save(run/'settings.json',cfg)
    need(not (run/'predictions.json').exists(),'lock exists')
    for k in KEYS:
        p,v,_,d=inputs(base,None,k,'sgbm')
        left=v[0]&np.isfinite(d)
        del d
        for y in TOPS:
            t=time.perf_counter()
            tag=f'{k}_{y}'
            meta=run/(tag+'.json')
            inp=run/(tag+'.npz')
            if resume and meta.exists():
                need(sha(inp)==load(meta)['output'],'changed block')
                continue
            mask=left[y:y+96].copy()
            mask[:16]=False
            mask[80:]=False
            ids=np.flatnonzero(mask).astype('int32')
            pred=proposals(engine,p,v,y,ids)
            for arm,a in pred.items():
                valid=a[:,:,0]>=0
                need(((a[:,:,0][valid]>=LOW)&(a[:,:,0][valid]<=HIGH)).all(),'range')
                need(np.array_equal(valid,a[:,:,4]>0),'missing')
                for col in (1,3):
                    ok=valid[:,0]&valid[:,col]
                    need((abs(a[ok,0,0]-a[ok,col,0])>=3).all(),'distinct')
            np.savez(inp,ids=ids,**pred)
            save(meta,dict(key=k,y=y,n=len(ids),output=sha(inp),any_peak={
                arm:int((a[:,:2,0]>=0).any(axis=1).sum()) for arm,a in pred.items()}))
            print(tag,len(ids),round(time.perf_counter()-t,2),'s',flush=True)
            del pred
    save(run/'predictions.json',signature(run))
    print('locked',sha(run/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lib','base','run'):
        p.add_argument(k,type=Path)
    p.add_argument('--resume',action='store_true')
    compute(**vars(p.parse_args()))
