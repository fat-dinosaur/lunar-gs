"""E034 nominal-A development: fixed transverse offsets. No correction inferred here."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/"phase_transfer")]
import phase33 as x
from phase33 import (np,scan32,PIDS,WINDOWS,CODES,SIDE,PARTS,ANCHORS,getblock,grid,
                     require,interpolate,save,CONTRAST,THRESHOLD)

STORE=ROOT/"local/observations/E034"
SOURCE=ROOT/"06_实验与结果/replication"
WIDTHS=(128,64)
OFFSET=range(-48,49)


@lru_cache(None)
def direction():
    with (HERE.parent/"repeat_geometry/nominal.csv").open(encoding="utf8",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["site"]=="primary" and
              float(r["east"])==float(r["north"])==0.]
    require(len(rows)==1,"center")
    r=rows[0]
    p,q,lat=float(r["A_slope_e"]),float(r["A_slope_n"]),float(r["lat"])
    require((p,q,lat)==(.786419187,-.038006218,-50.8045453),"reference geometry")
    # Exact center for camera lookup. The published transverse direction uses 6 decimals.
    scale=math.cos(math.radians(-50.94))/math.cos(math.radians(-50.804545))
    return (-q*scale/math.hypot(p,q),p/math.hypot(p,q))


def value(k,w,tau,h,cam,block,px=False):
    """Also enclose all native positive contributors by an inclusive line interval."""
    require(w in WIDTHS and tau in OFFSET and k in WINDOWS,"request")
    a,b=direction()
    e,n=(ANCHORS*(w/128.)).T
    e=e+a*tau
    n=n+256*k+b*tau
    out=np.empty((len(h),len(e)))
    foot=np.empty((*out.shape,4),np.int32) if px else None
    low,high=cam.nl,-1
    for t in range(0,len(h),512):
        g=slice(t,t+512)
        p=cam.project(e,n,h[g,None],min_margin=64.)
        val=interpolate(block,p.sample,p.line,valid=p.valid)
        require((p.valid & (p.margin>=64.) & val.valid & np.isfinite(val.signal)).all(),
                "missing support")
        out[g]=val.signal
        low=min(low,math.floor(float(p.line.min())))
        high=max(high,math.ceil(float(p.line.max())))
        if px:
            foot[g]=x.footprint(p,block)
    require(block.window.line0<=low<=high<block.window.line1,"held line range")
    return out,(low,high),foot


def scores(a,b):
    vals,rms=map(np.array,zip(*(x.curves(a[:,s],b[:,s],n) for s,n in zip(PARTS,SIDE,strict=True))))
    use=rms>=CONTRAST
    both=use.all(axis=0)
    counts=[int(ok.sum()) for ok in (*use,both)]
    return vals,rms,use,both,counts


def pick(h,v,ok,alt=None,avail=None):
    t=x.winner(v,ok)
    if t is None:
        return ()
    i,ties=t
    ans=(float(h[i]),ties,float(v[i]))
    if alt is not None:
        ans+=((float(alt[i]) if avail[i] else None),)
    return ans


def old(k,w,vals,rms,counts,metrics):
    base=json.loads(x.path(SOURCE/"E033/panels",k,w).read_bytes())
    require(counts==[base["ok7"],base["ok6"],base["ok_both"]],"old denominator")
    for code,m in zip(CODES,metrics,strict=True):
        for tag,now in zip(("joint","7","6"),m,strict=True):
            prev=base["pairs"][code][tag]
            require(bool(now)==(prev is not None),"absent peak")
            if not now:
                continue
            require(now[0]==prev["label"] and now[1]==prev["ties"]
                    and abs(now[2]-prev["score"])<=1.e-9,"old peak")
            if tag!="joint":
                require((now[3] is None)==(prev["transfer"] is None),"old texture")
                if now[3] is not None:
                    require(abs(now[3]-prev["transfer"])<=1.e-9,"old transfer")
    require(x.signature((grid(k),rms,vals))==base["digest_1e9"],"old grid/rms/corr signature")


def summarize(k,w,tau,h,a,b):
    v,rms,use,both,counts=scores(a,b)
    metrics=[]
    for j in range(len(CODES)):
        left,right=v[:,j,:]
        metrics.append((pick(h,np.minimum(left,right),both),
                        pick(h,left,use[0],right,use[1]),
                        pick(h,right,use[1],left,use[0])))
    if tau==0:
        old(k,w,v,rms,counts,metrics)
    return dict(t=tau,counts=counts,peak=metrics,signature=x.signature((h,rms,v)))


def data(k):
    cameras,boxes,sources=scan32.inputs()
    expected=json.loads((SOURCE/"E032/windows"/f"k{k+7:02d}.json").read_bytes())
    result=[]
    for pid in PIDS:
        block=getblock(pid,boxes[k][pid],sources[pid])
        require(block.packed_sha256==expected["quality"][pid]["sha256"],"window differs")
        result.append((cameras[pid],block))
    return result


def path(folder,k,w):
    return folder/f"k{k+7:02d}_w{w:03d}.json"


def process(job):
    folder,k,w=job
    start=time.perf_counter()
    h=grid(k)
    left,right=data(k)
    a,l1,_=value(k,w,0,h,*left)
    rows=[]
    for tau in sorted(OFFSET,key=lambda t:(abs(t),t)):
        b,l2,_=value(k,w,tau,h,*right)
        record=summarize(k,w,tau,h,a,b)
        record["lines"]=l2
        rows.append(record)
    obj=dict(k=k,width=w,n=len(h),lines=l1,direction=direction(),rows=sorted(rows,key=lambda r:r["t"]))
    save(path(folder,k,w),x.encode(obj))
    print(f"done k={k} width={w} positions={len(h)*len(OFFSET)} seconds={time.perf_counter()-start:.2f}",
          flush=True)
    return len(h)*len(OFFSET)


def main(args):
    require(ROOT==Path.cwd().resolve() and STORE==STORE.resolve() and
            re.fullmatch(r"offset[a-zA-Z0-9_-]{1,24}",args.folder),"output inside project")
    require(CONTRAST==.003 and THRESHOLD==.96 and len(CODES)==8 and direction()[1]>.99,"plan")
    out=STORE/args.folder
    require(out==out.resolve(),"linked output")
    out.mkdir(parents=True,exist_ok=args.resume)
    jobs=[]
    total=0
    for w in WIDTHS:
        for k in WINDOWS:
            f=path(out,k,w)
            if args.resume and f.exists():
                obj=json.loads(f.read_bytes())
                require((obj["k"],obj["width"],obj["n"])==(k,w,len(grid(k))) and
                        [r["t"] for r in obj["rows"]]==list(OFFSET),"partial file")
                total+=len(OFFSET)*len(grid(k))
            else:
                jobs.append((out,k,w))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        total+=sum(pool.map(process,jobs))
    require(total==36629722,"grid")
    print("complete",total,"joint candidates per map",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True)
    p.add_argument("--workers",type=int,choices=range(1,6),default=3)
    p.add_argument("--resume",action="store_true")
    main(p.parse_args())
