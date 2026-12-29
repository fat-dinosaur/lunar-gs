"""Native four-image stereo, late fusion, and a preference for the closer surface, E060."""
import sys
import time
from pathlib import Path
import numpy as np
from trial59 import TOPS,STATIONS,KEYS,REC,ROOT,HERE,need,save,load,open_file,sha,signature as signature59
LIB=REC.parent/'reviews/R288'
sys.path.insert(0,str(LIB))
import cpu_stereo as classic
LARGE=(1,4,16,32,96)
DIRECT=('N','D','N0',*('N'+str(j) for j in LARGE),'D4','edge')
CLASSIC=('max','mean','joint','angle','texture','post','late','pcpost','pclate')
ALL=('M','F','H',*DIRECT,*CLASSIC)

def load_images(base,s):
    inp=load(REC/'E044/predictions.json')['views']
    data={k:[] for k in ['left','right','valid_left','valid_right']}
    for k in (s+'_30',s+'_270'):
        with open_file(base/'inputs'/(k+'.npz'),inp[k]['input_sha256']) as src:
            for key in data:
                a=src[key]
                if key.startswith('valid'):
                    a=a.astype(bool)
                else:
                    need(a.dtype.kind in 'iu' and 0<=a.min()<=a.max()<=4095,'12-bit data')
                    a=a.astype(np.uint16)
                data[key].append(a)
    return tuple(np.stack(v) for v in data.values())

def signed(a):
    p,q,d,e,m=[a[x] for x in ('p0','p1','d0','d1','M')]
    near,far=np.fmax(p,q),np.fmin(p,q)
    out={'N':near,'D':far,'N0':np.fmax(d,e)}
    for t in LARGE:
        out['N'+str(t)]=np.where(abs(p-q)>t,near,m)
    out['D4']=np.where(abs(p-q)>4,far,m)
    edge=((d>=64)&(d<=65))|((e>=64)&(e<=65))
    out['edge']=np.where(edge&(abs(d-e)>4),near,m)
    for name,field in out.items():
        need(np.array_equal(np.isfinite(field),np.isfinite(m)),name+' support')
    return out

def pc_late(images,a,y):
    core=slice(3,3+64)
    pack=[img[:,y-3:y+67] for img in images]
    p,q=(np.pad(a[k],((3,3),(0,0)),constant_values=np.nan) for k in ('p0','p1'))
    sel=classic.postselect(*pack,p,q)
    merged=classic.late_fuse(p,q,sel)
    return dict(pcpost=sel[core],pclate=merged[core])

def compare(first,second):
    matched=np.isfinite(first)&np.isfinite(second)
    return dict(missing=int((np.isfinite(first)!=np.isfinite(second)).sum()),
                changed=int(((first!=second)&matched).sum()),common=int(matched.sum()))

def signature(run):
    s=load(run/'settings.json')
    need(s['arms']==list(ALL) and all(sha(ROOT/p)==h for p,h in s['code'].items()),'settings')
    stations={}
    for k in STATIONS:
        st=load(run/(k+'.json'))
        need(st['station']==k and st['fb']>0,'station')
        for top in TOPS:
            fn=f'{k}_{top}.npz'
            need(sha(run/fn)==st['files'][fn],'forecast file')
        stations[k]=st
    return dict(settings=s,stations=stations)

def run(base,old,origin,out):
    lock=load(REC/'E059/predictions.json')
    need(signature59(origin)==lock and not out.exists(),'old inputs or output exists')
    out.mkdir(parents=True)
    paths=[HERE/'trial60.py',HERE/'check60.py',HERE/'trial59.py',LIB/'cpu_stereo.py',
           REC/'E059/predictions.json',REC.parent/'protocols/E060_多灯立体.md']
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    hashes.update(lock['settings']['code'])
    save(out/'settings.json',dict(arms=list(ALL),code=hashes,numpy=np.__version__,opencv=classic.cv.__version__))
    for station in STATIONS:
        t=time.perf_counter()
        images=load_images(base,station)
        fields=classic.compare(*images,include_wta=False)
        prev=load(REC/'E046/predictions.json')['stations'][station]['predictions']
        meta=dict(station=station,fb=lock['stations'][station]['fb'],files={},compare={})
        with open_file(old/(station+'_J.npz'),prev['J']['sha256']) as data:
            meta['joint_compare']=compare(data['disparity_px'],fields['joint'])
        for top in TOPS:
            name=f'{station}_{top}.npz'
            row=slice(top+16,top+80)
            with np.load(origin/name,allow_pickle=False) as before:
                a={k:before[k] for k in ('M','F','H','p0','p1','d0','d1')}
            comp={k:compare(a['d'+k],fields['single'+k][row]) for k in ('0','1')}
            meta['compare'][str(top)]=comp
            result={k:a[k] for k in ('M','F','H')}
            result.update(signed(a))
            result.update({k:fields[k][row] for k in CLASSIC if k in fields})
            result.update(pc_late(images,a,top+16))
            need(set(result)==set(ALL),'arms')
            np.savez(out/name,**result)
            meta['files'][name]=sha(out/name)
        save(out/(station+'.json'),meta)
        del fields,images
        print(station,round(time.perf_counter()-t,2),'s',flush=True)
    save(out/'predictions.json',signature(out))
    print(sha(out/'predictions.json'))

if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('E042_RUN E046_PRED E059_RUN NEW_RUN')
    run(*map(Path,sys.argv[1:]))
