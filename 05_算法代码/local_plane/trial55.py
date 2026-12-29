"""Freeze image-only E055 predictions first; no score file or scan input."""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
from trial51 import HERE,ROOT,REC,TOPS,KEYS,need,load,save,sha,inputs
from trial54 import signature as prior
from read55 import strips,AUX,NEW,OLD

LOCK=REC/'E054/predictions.json'
FILES=['read55.py','trial55.py','check55.py','trial54.py','trial51.py','read54.py','surface54.py',
       'plane.py','../stereo_gs/lock49.py']

def signature(run):
    cfg=load(run/'settings.json')
    need(cfg['new']==list(NEW) and cfg['old']==list(OLD)
         and all(sha(ROOT/k)==v for k,v in cfg['code'].items()),'settings')
    blocks={}
    for k in KEYS:
        for y in TOPS:
            tag=f'{k}_{y}'
            state=load(run/(tag+'.json'))
            need(k==state['key'] and y==state['y'] and
                 sha(run/(tag+'.npz'))==state['output'],'prediction')
            blocks[tag]=state
    return dict(settings=cfg,blocks=blocks)

def compute(base,e54,out,resume=False):
    previous=load(LOCK)
    need(prior(e54)==previous,'E054 frozen fields')
    refs=[(HERE/f).resolve() for f in FILES]+[LOCK,REC/'E044/predictions.json']
    code={f.relative_to(ROOT).as_posix():sha(f) for f in refs}
    code.update(previous['settings']['code'])
    meta=dict(code=code,numpy=np.__version__,python=sys.version,
              new=list(NEW),old=list(OLD),aux=list(AUX))
    if resume:
        need(meta==load(out/'settings.json'),'settings changed')
    else:
        out.mkdir(parents=True)
        save(out/'settings.json',meta)
    need(not (out/'predictions.json').exists(),'already locked')
    for k in KEYS:
        p,v,_,d=inputs(base,None,k,'sgbm')
        for y in TOPS:
            now=time.perf_counter()
            s=slice(y,y+96)
            tag=f'{k}_{y}'
            report=out/(tag+'.json')
            blob=out/(tag+'.npz')
            if resume and report.exists():
                need(sha(blob)==load(report)['output'],'resume altered')
                continue
            with np.load(e54/(tag+'.npz'),allow_pickle=False) as a:
                active=a['active']
                need(np.array_equal(active,v[0,s]&np.isfinite(d[s])),'initial')
                fit=a['fit']
            query=active.copy()
            query[:16]=False
            query[80:]=False
            with np.load(e54/(tag+'_out.npz'),allow_pickle=False) as a:
                old={m:a[m] for m in OLD}
            pred=strips(p[:,s],v[:,s],d[s],active,query,fit,old)
            np.savez(blob,**pred)
            stat=dict(key=k,y=y,n=int(query.sum()),linked=int(pred['gathered'].sum()),
                      switched=int(pred['switched'].sum()),large=int(pred['large'].sum()),
                      single=int((pred['support_count']==1).sum()),output=sha(blob))
            save(report,stat)
            print(tag,stat['n'],stat['linked'],stat['switched'],round(time.perf_counter()-now,2),
                  's',flush=True)
            del pred,fit
    save(out/'predictions.json',signature(out))
    print('locked',sha(out/'predictions.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','e54','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    compute(a.base,a.e54,a.out,a.resume)
