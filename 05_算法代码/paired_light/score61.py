"""E061 frozen estimator vs E060 on the full decision support."""
import sys
from pathlib import Path
import numpy as np
from measure60 import STATIONS, Reference, REC, HOME, need, upstream59, extract, load, save, signature as e60lock
from trial61 import BASE, ARMS, signature

def score(base,e59,e60,run,out):
    need(not out.exists(),'new result only')
    lock=load(REC/'E061/predictions.json')
    prev=load(REC/'E060/predictions.json')
    need(signature(run)==lock and e60lock(e60)==prev and upstream59(e59)==load(HOME/'predictions.json'),'locks')
    rows=[]
    for s in STATIONS:
        fb=lock['stations'][s]['fb']
        need(fb==prev['stations'][s]['fb'],'camera')
        ref=Reference(base,e59,s,fb)
        data=extract(run,s)
        old=extract(e60,s)
        need(set(data)==set(ARMS),'arm set')
        for name in BASE:
            data[name]=old[name]
        del old
        for name in (*BASE,*ARMS):
            finite=np.isfinite(data[name])
            need(finite[ref.union].all(),'missing support '+name)
            if name=='H':
                # Joint matching may also recover addresses outside the original union.
                # Never score these extra cells.
                print(s,'H extra outside union',int((finite&~ref.union).sum()),flush=True)
            else:
                need(np.array_equal(finite,ref.union),'extra support '+name)
            rows+=ref.stats(name,data[name],data['M'],ref.union)
        print(s,len(rows),flush=True)
        del ref,data
    save(out,dict(rows=rows))

if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('POLAR E059_RUN E060_RUN E061_RUN NEW_SCORES')
    score(*map(Path,sys.argv[1:]))
