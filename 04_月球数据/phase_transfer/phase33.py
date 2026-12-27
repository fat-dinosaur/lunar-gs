"""E033. Nominal A-only phase transfer with all eight within-square correspondences."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
import re
import sys

for key in ("MKL","OMP","OPENBLAS","BLIS","NUMEXPR"):
    os.environ[key+"_NUM_THREADS"]="1"

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"primary_pilot")]
from primary_reader import interpolate
from primary_screen.screen import PARTS,ANCHORS,grid,CONTRAST,THRESHOLD
from fetch32 import PIDS,WINDOWS,getblock,require,save,CACHE
import scan32

STORE=ROOT/"local/observations/E033"
WIDTHS=(128,64,32,16)
SIDE=(7,6)
CODES=("I","R90","R180","R270","M","R90M","R180M","R270M")


def transforms(n):
    """Index second image at T(x,y). x=E,y=N, ascending in the arrays."""
    y,x=np.indices((n,n))
    members=[]
    for mirror in (False,True):
        u,v=(n-1-x if mirror else x),y
        for _ in range(4):
            members.append((v*n+u).ravel())
            u,v=n-1-v,u
    m=np.array(members)
    require(len(np.unique(m,axis=0))==8 and (np.sort(m)==np.arange(n*n)).all(),"D4")
    return m


def footprint(p,block):
    """Flatten positive contributors within one native rectangle. -1 means zero weight."""
    y=p.line-block.window.line0
    x=p.sample-block.window.sample0
    i,j=x.astype(np.int32),y.astype(np.int32)
    rows,cols=block.window.shape
    require((x>=0).all() and (y>=0).all() and (x<=cols-1).all() and (y<=rows-1).all()
            and rows*cols<2**31-1,"outside E032")
    # Integer side of an exact grid hit contributes only once.
    a=j*cols+i
    return np.stack([a,np.where(x>i,a+1,-1),np.where(y>j,a+cols,-1),
                     np.where((x>i)&(y>j),a+cols+1,-1)],axis=-1)


def collect(k,width,cameras,boxes,sources,h):
    e,n=(ANCHORS*(width/128.)).T
    signal=[]; pixels=[]; sizes=[]
    record=json.loads((ROOT/"06_实验与结果/replication/E032/windows"/f"k{k+7:02d}.json").read_bytes())
    for pid in PIDS:
        block=getblock(pid,boxes[k][pid],sources[pid])
        require(block.packed_sha256==record["quality"][pid]["sha256"],"E032 window bytes")
        values=np.empty((len(h),len(e)))
        support=np.empty(values.shape+(4,),dtype=np.int32)
        for t in range(0,len(h),384):
            ix=slice(t,t+384)
            p=cameras[pid].project(e,n+256*k,h[ix,None],min_margin=64.)
            sample=interpolate(block,p.sample,p.line,valid=p.valid)
            require((p.valid & (p.margin>=64.) & sample.valid & np.isfinite(sample.signal)).all(),
                    "missing support: stop")
            values[ix]=sample.signal
            support[ix]=footprint(p,block)
        signal.append(values); pixels.append(support); sizes.append(block.raw.size)
    return signal,pixels,sizes


def curves(a,b,n):
    """One fixed contrast mask per phase, independent of the D4 order."""
    a=a-a.mean(axis=1,keepdims=True)
    b=b-b.mean(axis=1,keepdims=True)
    sa=np.sqrt(np.mean(a*a,axis=1))
    sb=np.sqrt(np.mean(b*b,axis=1))
    scores=[]
    with np.errstate(divide="ignore",invalid="ignore"):
        for order in transforms(n):
            scores.append(np.clip(np.mean(a*b[:,order],axis=1)/(sa*sb),-1.,1.))
    return np.array(scores),np.minimum(sa,sb)


def shared(pix,size,j,indices):
    """Test the entire sweep and the selected labels. Count unique pixels on the test side."""
    train,check=PARTS[j],PARTS[1-j]
    seen=np.zeros(size+1,bool)
    seen[pix[:,train,:].ravel()]=True
    seen[-1]=False
    result={}
    for i in sorted(indices):
        x=pix[i,check]
        distinct=np.unique(x[x>=0])
        y=pix[i,train]
        overlap=np.isin(x,y[y>=0])
        require(np.all(~overlap|seen[x]),"support nesting")
        result[i]=dict(n=int(len(distinct)),any_native=int(seen[distinct].sum()),
                       here_native=int(np.isin(distinct,y[y>=0]).sum()),
                       any_points=int(seen[x].any(axis=1).sum()),
                       here_points=int(overlap.any(axis=1).sum()))
    return result


def winner(vals,ok):
    require(np.isfinite(vals[ok]).all(),"undefined above contrast")
    if not ok.any():
        return None
    top=vals[ok].max()
    rows=np.flatnonzero(ok & (vals==top))
    return int(rows[0]),int(len(rows))


def diff(a,b):
    require(np.array_equal(np.isfinite(a),np.isfinite(b)),"finite mismatch")
    return float(np.nanmax(np.abs(a-b)))


def against32(k,h,score,rms):
    with np.load(CACHE/"screen01"/f"k{k+7:02d}_base.npz",allow_pickle=False) as z:
        require(np.array_equal(h,z["h"]),"grid mismatch")
        qual=rms>=CONTRAST
        joint=np.where(qual.all(axis=0),score.min(axis=0),np.nan)
        info=dict(corr=diff(score,z["corr"].T),rms=diff(rms,z["contrast"].T),
                  score=diff(joint,z["score"]))
        require(max(info.values())<=1.e-10 and np.array_equal(qual,z["contrast"].T>=CONTRAST)
                and np.nanargmax(joint)==np.nanargmax(z["score"])
                and np.array_equal(joint>=THRESHOLD,z["score"]>=THRESHOLD),"E032 cross-check")
        require(not z["flags"].any(),"unknown support")
    return info


def signature(arrays):
    digest=sha256()
    for a in arrays:
        v=np.where(np.isfinite(a),a,-2.)
        digest.update(np.rint(v*1e9).astype("<i8").tobytes())
    return digest.hexdigest()


def run_one(k,width):
    require(width in WIDTHS and k in WINDOWS,"development window")
    h=grid(k)
    (a,b),pix,sizes=collect(k,width,*scan32.inputs(),h)
    vals,rms=map(np.array,zip(*(curves(a[:,s],b[:,s],n) for s,n in zip(PARTS,SIDE,strict=True))))
    ok=rms>=CONTRAST
    joint=ok.all(axis=0)
    match=against32(k,h,vals[:,0],rms) if width==128 else None
    wins=[[winner(sc,ok[j]) for sc in vals[j]] for j in range(2)]
    look=[]
    for j in range(2):
        indices={w[0] for w in wins[j] if w is not None}
        look.append([shared(p,count,j,indices) for p,count in zip(pix,sizes,strict=True)])
    pairs={}
    for m,code in enumerate(CODES):
        item={}
        t=winner(vals[:,m].min(axis=0),joint)
        item["joint"]=None if t is None else dict(index=t[0],ties=t[1],label=float(h[t[0]]),
                                                   score=float(vals[:,m,t[0]].min()))
        for j,n in enumerate(SIDE):
            d=wins[j][m]
            key=str(n)
            if d is None:
                item[key]=None
                continue
            i,ties=d
            item[key]=dict(index=i,ties=ties,label=float(h[i]),score=float(vals[j,m,i]),
                           transfer=float(vals[1-j,m,i]) if ok[1-j,i] else None,
                           native=[cam[i] for cam in look[j]])
        pairs[code]=item
    return dict(k=k,width=width,n=len(h),ok7=int(ok[0].sum()),ok6=int(ok[1].sum()),
                ok_both=int(joint.sum()),repeat32=match,pairs=pairs,
                digest_1e9=signature((h,rms,vals)))


def path(folder,k,width):
    return folder/f"k{k+7:02d}_w{width:03d}.json"


def encode(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode("ascii")


def one(task):
    out,k,width=task
    obj=run_one(k,width)
    save(path(out,k,width),encode(obj))
    print("verified",k,width,obj["n"],flush=True)
    return obj["n"]


def main(args):
    require(ROOT==Path.cwd().resolve() and STORE.resolve()==STORE and
            re.fullmatch(r"phase[a-zA-Z0-9_-]{1,24}",args.folder),"root or new folder")
    require(CONTRAST==.003 and THRESHOLD==.96 and tuple(SIDE)==(7,6),"rules")
    out=STORE/args.folder
    out.mkdir(parents=True,exist_ok=False)
    jobs=[(out,k,w) for k in WINDOWS for w in WIDTHS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        count=sum(pool.map(one,jobs))
    require(count==4*188813,"incomplete panel")
    print("complete",count,"label-width positions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True)
    p.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    main(p.parse_args())
