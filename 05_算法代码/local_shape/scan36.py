"""E036. Exhaustive common height lattice, compressed only after argmax."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import re
import time

import shape36 as q
from shape36 import (s, np, ROOT, PIDS, CODES, WIDTHS, WINDOWS, PARTS, SIDE, require,
                     offsets, previous, axis, path, family, models, readout, separation)

STORE = ROOT/"local/observations/E036"


def book(k,w,t,cam,block,fine):
    image,span,where = s.value(k,w,t,fine,cam,block,px=True)
    side = []
    for j in PARTS:
        mask = np.zeros(block.raw.size+1,bool)
        mask[where[:,j,:].ravel()] = True
        mask[-1] = False
        side.append(mask)
    overlap = int(np.sum(side[0] & side[1]))
    require(overlap==0, "full lattice support overlap")
    return image, dict(lines=list(span), sizes=[int(v.sum()) for v in side],overlap=overlap), side


def baseline(k,w,t,left,right):
    h=s.grid(k)
    a,_,_ = s.value(k,w,0,h,*left)
    b,lines,_ = s.value(k,w,t,h,*right)
    p=s.summarize(k,w,t,h,a,b)
    p["lines"]=list(lines)
    require(s.x.encode(p)==s.x.encode(previous(k,w)), "E034 mismatch before trimming")
    return p["signature"]


def direct(k,w,t,winners,views,lookup):
    keys = sorted(set((r["index"],r["label"]) for win in winners for r in win if r))
    require(keys,"no candidates")
    shapes = family()[1]
    h = np.array([z+shapes[i]/8 for i,z in keys])
    saved=[]
    images=[]
    for change,(cam,block),(cube,sides) in zip((0,t),views,lookup,strict=True):
        u,v=s.direction()
        e,n=(s.ANCHORS*(w/128.)).T
        hit=cam.project(e+change*u,n+k*256+change*v,h,min_margin=64.)
        val=s.interpolate(block,hit.sample,hit.line,valid=hit.valid)
        require((hit.valid & (hit.margin>=64.) & val.valid & np.isfinite(val.signal)).all(), "projection")
        foot=s.x.footprint(hit,block)
        fine=axis(k)[0]
        expected=cube[np.rint(8*(h-fine[0])).astype(int),np.arange(85)]
        err=float(np.max(abs(val.signal-expected)))
        require(err<1e-9,"direct signal")
        for j,sl in enumerate(PARTS):
            ids=foot[:,sl,:]
            require((sides[j][ids] | (ids==-1)).all() and not sides[1-j][ids].any(),"held footage")
        saved.append(err)
        images.append(val.signal)
    values,_,use,both,_=s.scores(*images)
    worst=0.
    for i,entry in enumerate(winners):
        m=i%len(CODES)
        for j,r in enumerate(entry):
            if not r:
                continue
            pos=keys.index((r["index"],r["label"]))
            if not j:
                require(both[pos],"joint")
                diff=abs(min(values[:,m,pos])-r["score"])
            else:
                a,b=j-1,2-j
                require(use[a,pos] and use[b,pos]==(r["transfer"] is not None),"cross eligibility")
                diff=abs(values[a,m,pos]-r["score"])
                if use[b,pos]:
                    diff=max(diff,abs(values[b,m,pos]-r["transfer"]))
            worst=max(worst,float(diff))
    require(worst<1e-9,"direct correlations")
    return dict(n=len(keys),max_signal_error=saved,max_score_error=worst)


def evaluate(k,w):
    t=offsets()[k,w]
    left,right=s.data(k)
    coarse=baseline(k,w,t,left,right)
    fine,idx,h=axis(k)
    a,sa,mask_a=book(k,w,0,*left,fine)
    b,sb,mask_b=book(k,w,t,*right,fine)
    gaps=separation(k,w,[sa["lines"],sb["lines"]])
    panels=[]
    for delta in family()[1]:
        take=idx[:,None]+delta
        v,rms,use,both,counts=s.scores(a[take,np.arange(85)],b[take,np.arange(85)])
        metrics=[]
        for j in range(len(CODES)):
            x,y=v[:,j,:]
            metrics.append((s.pick(h,np.minimum(x,y),both),
                            s.pick(h,x,use[0],y,use[1]),s.pick(h,y,use[1],x,use[0])))
        panels.append(dict(counts=counts,peak=metrics,signature=s.x.signature((h,rms,v))))
    winners=[readout([u["peak"][m] for u in panels],selection)
             for selection in models().values() for m in range(len(CODES))]
    audit=direct(k,w,t,winners,(left,right),((a,mask_a),(b,mask_b)))
    return dict(k=k,width=w,n=len(h),tau=t,nfine=len(fine),direct=audit,range_m=[float(h[0]),float(h[-1])],
                old=coarse,cameras=[sa,sb],unqueried_rows=gaps,profiles=panels)


def job(args):
    dest,k,w=args
    start=time.perf_counter()
    obj=evaluate(k,w)
    s.save(path(dest,k,w),s.x.encode(obj))
    print(f"saved k={k} width={w} direct={obj['direct']['n']} seconds={time.perf_counter()-start:.1f}",
          flush=True)
    return obj["n"]*len(obj["profiles"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    args=p.parse_args()
    require(q.Path.cwd().resolve()==ROOT and STORE==STORE.resolve() and
            re.fullmatch(r"fit[A-Za-z0-9_-]{1,24}",args.folder),"output")
    folder=STORE/args.folder
    require(folder==folder.resolve(),"linked output")
    folder.mkdir(parents=True,exist_ok=args.resume)
    jobs=[]
    total=0
    for w in WIDTHS:
        for k in WINDOWS:
            f=path(folder,k,w)
            if args.resume and f.is_file():
                obj=json.loads(f.read_bytes())
                require((obj["k"],obj["width"],obj["n"],len(obj["profiles"]))==
                        (k,w,len(axis(k)[1]),225),"resume mismatch")
                total+=225*obj["n"]
            else:
                jobs.append((folder,k,w))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        total+=sum(pool.map(job,jobs))
    require(total==2*188081*225,"design")
    print("complete",total,"positions per correspondence",flush=True)


if __name__=="__main__":
    main()
