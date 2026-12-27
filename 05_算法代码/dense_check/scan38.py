"""E038. New positions for locked E036 surfaces. Never refit or swap a winner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"local_shape")]
import shape36 as q
from shape36 import np,s,require,MODELS,WIDTHS,WINDOWS,PIDS,PARTS,NA
from scan36 import book

STORE = ROOT/"local/observations/E038"
TRIALS = s.SOURCE.parents[0]/"records/E036/trials.csv"
TAGS = ("all","clean","guard")
PHASES = ("a","b")
KEYS = tuple(v+f for v in MODELS for f in PHASES)
CTRL = ("orig","flat","flip")
Y,X = np.meshgrid(np.arange(-63,64,2)/64,np.arange(-63,64,2)/64,indexing="ij")
XY = np.column_stack((X.ravel(),Y.ravel()))
XY.flags.writeable = False


@lru_cache(None)
def winners():
    with TRIALS.open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    tab = {(int(r["k"]),int(r["width_m"]),r["model"]):r for r in rows if r["method"]=="I"}
    require(len(rows)==960 and len(tab)==120,"E036")
    return tab


def dense(row,side,controls):
    i = int(row[side+"_index"])
    h = float(row[side+"_label"])
    (kind,a,b,d) = q.family()[0][i]
    require((kind,a,b,d)==(row[side+"_kind"],*[int(row[side+"_"+f]) for f in "xyd"]), "parameters")
    x,y=XY.T
    r=x*x+y*y
    basis = np.exp(-2*r) if kind=="G" else np.maximum(1.-r,0.)**2
    plane = a*x+b*y
    original = plane+d*basis
    key=row["model"]+side
    if d:
        level = plane+d*basis.mean()
        for name,value in (("flat",level),("flip",level-d*(basis-basis.mean()))):
            controls[key+"_"+name]=h+np.rint(8*value)/8
    return h+np.rint(8*original)/8


def domain(k,w):
    frozen,other,anchors={},{},{}
    for name in KEYS:
        row=winners()[k,w,name[0]]
        col=name[1]+"_"
        require(row[col+"index"]!=NA and int(row["tau"])==q.offsets()[k,w],"missing E036 candidate")
        anchors[name]=float(row[col+"label"])+q.family()[1][int(row[col+"index"])]/8
        frozen[name]=dense(row,name[1],other)
    heights={**frozen,**other}
    limits=s.grid(k)
    require(all(z.min()>=limits[0] and z.max()<=limits[-1] for z in heights.values()),"image domain")
    return anchors,heights


def sample(k,w,t,view,xy,heights):
    cam,block=view
    e,n=(xy*(w/2.)).T
    u,v=s.direction()
    p=cam.project(e+t*u,n+256*k+t*v,np.stack(list(heights.values())),min_margin=64.)
    out=s.interpolate(block,p.sample,p.line,valid=p.valid)
    require((p.valid & (p.margin>=64.) & out.valid & np.isfinite(out.signal)).all(),"bounds")
    px=s.x.footprint(p,block)
    lines=[int(np.floor(p.line.min())),int(np.ceil(p.line.max()))]
    return dict(zip(heights,out.signal,strict=True)),dict(zip(heights,px,strict=True)),lines


def original(k,w,t,views,anchors):
    first,second=[sample(k,w,shift,view,q.ANCHORS,anchors)[0]
                  for shift,view in zip((0,t),views,strict=True)]
    err=0.
    for name in KEYS:
        col=name[1]+"_"
        old=winners()[k,w,name[0]]
        v,_,use,_,_=s.scores(first[name][None,:],second[name][None,:])
        for j in range(2):
            prior=old[col+("score" if name[1]==PHASES[j] else "transfer")]
            require(use[j,0]==(prior!=NA), "prior phase eligibility")
            if prior!=NA:
                err=max(err,abs(float(v[j,0,0])-float(prior)))
    require(err<1e-9, "prior prediction")
    return err


def expand(mask,shape):
    # Chebyshev distance 1. Zero weights in footprint() index the last, always false, element.
    a=mask[:-1].reshape(shape)
    x=np.pad(a,1)
    out=np.zeros_like(mask)
    y=out[:-1].reshape(shape)
    for i in range(3):
        for j in range(3):
            y |= x[i:i+shape[0],j:j+shape[1]]
    return out


def mask_summary(ok):
    ix=np.flatnonzero(ok)
    x,y=XY[ix].T
    counts=[int(np.count_nonzero((a*x>0)&(b*y>0))) for b in (-1,1) for a in (-1,1)]
    require(sum(counts)==len(ix),"quadrants")
    return dict(n=int(len(ix)),quadrants=counts,bits=np.packbits(ok,bitorder="little").tobytes().hex(),
                digest=sha256(ix.astype("<i4").tobytes()).hexdigest())


def moments(a,b,ok):
    # m_aa, m_bb and three cross moments. Means removed once on the common support.
    if not np.any(ok):
        return None
    x,y=XY[ok].T
    u,v=a[ok],b[ok]
    u=u-u.mean()
    v=v-v.mean()
    cross=[float(np.mean(u*v))]
    for keys in ((y,x),(x,y)):
        order=np.lexsort(keys)
        paired=np.roll(order,-int(len(order)//2))
        cross.append(float(np.mean(u[order]*v[paired])))
    return [float(np.mean(u*u)),float(np.mean(v*v)),*cross]


def capture(k,w,views,heights,t):
    signals=[]
    spans=[]
    clean={name:[np.ones(len(XY),bool) for _ in TAGS] for name in heights}
    source=json.loads(q.path(s.SOURCE/"E036/panels",k,w).read_bytes())
    for shift,view,previous in zip((0,t),views,source["cameras"],strict=True):
        values,foot,lines=sample(k,w,shift,view,XY,heights)
        _,audit,masks=book(k,w,shift,*view,q.axis(k)[0])
        require(previous==audit,"address history")
        train=masks[0] | masks[1]
        guard=expand(train,view[1].raw.shape)
        for name,px in foot.items():
            for j,seen in enumerate((train,guard),start=1):
                clean[name][j]&=~seen[px].any(axis=1)
        signals.append(values)
        spans.append(lines)
    gaps=q.separation(k,w,spans)
    groups=[]
    for j,tag in enumerate(TAGS):
        common=np.logical_and.reduce([clean[name][j] for name in KEYS])
        main={name:moments(*(r[name] for r in signals),common) for name in KEYS}
        extra={}
        for key in KEYS:
            if key+"_flip" not in heights:
                continue
            trio=[key,key+"_flat",key+"_flip"]
            ok=common & clean[trio[1]][j] & clean[trio[2]][j]
            stats=[moments(*(r[name] for r in signals),ok) for name in trio]
            extra[key]=dict(mask=mask_summary(ok),moments=stats)
        groups.append(dict(tag=tag,mask=mask_summary(common),moments=main,extra=extra))
    return groups,gaps,spans


def run(job):
    folder,k,w=job
    start=time.perf_counter()
    t=q.offsets()[k,w]
    anchors,heights=domain(k,w)
    views=s.data(k)
    ref_error=original(k,w,t,views,anchors)
    panels,gaps,spans=capture(k,w,views,heights,t)
    doc=dict(k=k,width=w,tau=t,old_error=ref_error,spacing=gaps,lines=spans,groups=panels)
    s.save(q.path(folder,k,w),s.x.encode(doc))
    print(f"done k={k} w={w} seconds={time.perf_counter()-start:.1f}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True)
    p.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    args=p.parse_args()
    require(ROOT==Path.cwd().resolve() and STORE==STORE.resolve() and
            re.fullmatch(r"fresh[A-Za-z0-9_-]{1,24}",args.folder),"destination")
    dest=STORE/args.folder
    require(dest.resolve()==dest,"linked folder")
    dest.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,[(dest,k,w) for w in WIDTHS for k in WINDOWS]))
    print("30 dense windows",flush=True)


if __name__=="__main__":
    main()
