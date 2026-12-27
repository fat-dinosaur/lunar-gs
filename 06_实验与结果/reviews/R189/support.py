"""R189 independent geometry and support. Only the registered A camera API is shared."""
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUB = HERE.parents[1]
CACHE = ROOT/"local/R189"
PIDS = ("M188670665RC", "M188684964RC")
KS = range(-7,8)
PRIORITY = [(-2,64),(4,64),(2,128)]
JOBS = PRIORITY + [i for i in product(KS,(64,128)) if i not in PRIORITY]
SLICES = [slice(49),slice(49,85)]
AXES = [[-64,-44,-20,0,20,44,64],[-54,-32,-10,10,32,54]]
OLD = np.array([(x,y) for a in AXES for y,x in product(a,repeat=2)])/64.
S = np.arange(4096)
NEW = np.column_stack((S%64,S//64))/32.-63/64.
D = np.array([.038006218*math.cos(math.radians(-50.94))/math.cos(math.radians(-50.804545)),
              .786419187])/math.hypot(.786419187,.038006218)
COEF = (0,-2,2,-4,4)
FAMILY = [(m,a,b,d) for a,b,d in product(COEF,repeat=3) for m in (("G","P") if d else ("T",))]


def check(cond,*args):
    if not cond:
        raise ValueError(args)


def cameras():
    try:
        import spiceypy
    except ModuleNotFoundError:
        sys.path.append("local/pkg/Lib/site-packages")
        import spiceypy
        sys.path.pop()
    sys.path.insert(0,str(Path.cwd()/"04_月球数据"))
    import repeat_projection as rp
    check(Path(rp.__file__).resolve().parent==Path.cwd()/"04_月球数据/repeat_projection","camera path")
    cam = rp.build("primary","A")
    check(tuple(cam)==PIDS,"A only")
    return list(cam.values())


def stem(k,w):
    check((k,w) in JOBS,"bounds")
    return f"k{k+7:02d}_w{w:03d}"


def panel(exp,k,w):
    return json.loads((PUB/f"replication/E0{exp}/panels"/(stem(k,w)+".json")).read_bytes())


def trials(exp):
    with (PUB/f"records/E0{exp}/trials.csv").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def boxes(k):
    check(k in KS,"window")
    p=json.loads((PUB/"replication/E032/windows"/f"k{k+7:02d}.json").read_bytes())
    check(p["k"]==k and set(p["quality"])==set(PIDS),"E032 record")
    return [p["quality"][pid] for pid in PIDS]


@lru_cache(None)
def limits():
    with (ROOT/"04_月球数据/primary_gate/intervals.csv").open("rb",buffering=0) as f:
        b=b"".join(f.readline() for _ in range(121)).replace(b"\r\n",b"\n")
    check(sha256(b).hexdigest()=="dc8d54da53dcba10daa01fea6cf21a16a8f6c2f562bce395b6da33f7dace366f","domain")
    t = {(r["group"],int(r["k"])):(float(r["low_m"]),float(r["high_m"]))
         for r in csv.DictReader(b.decode().splitlines()) if r["half_m"]=="164"}
    out = {}
    for k in KS:
        a,b = (t[p,k] for p in PIDS)
        lo,hi = 8*max(a[0],b[0]),8*min(a[1],b[1])
        check(lo.is_integer() and hi.is_integer(),"baseline endpoints not in book")
        out[k]=int(lo),int(hi)
    return out


def height_sets(k):
    lo,hi = limits()[k]
    return np.arange(lo,hi+1),np.arange(((lo+99)//4)*4,hi-95,4)


def ticks(m,a,b,d,xy):
    x,y=xy.T
    s=x*x+y*y
    f=np.exp(-2*s) if m=="G" else np.square(np.clip(1-s,0.,1.))
    return np.rint(8*(a*x+b*y+d*f)).astype(int)


@lru_cache(None)
def shifts():
    t=np.stack([ticks(*p,OLD) for p in FAMILY])
    check(t.shape==(225,85) and len(np.unique(t,axis=0))==225 and abs(t).max()<=96,"dictionary")
    return t


def reachable(k):
    grid,base=height_sets(k)
    # Each residue class gives a union of overlapping progressions of step four.
    ok=np.zeros((len(grid),85),bool)
    for j,delta in enumerate(shifts().T):
        for r in range(4):
            a=delta[delta%4==r]
            if len(a):
                check(np.ptp(a)<=base[-1]-base[0],"progression")
                ok[base[0]+min(a)-grid[0]:base[-1]+max(a)-grid[0]+1:4,j]=True
    return ok


def position(k,w,t,xy=OLD):
    x,y=(xy*w*.5).T
    return x+t*D[0],(y+256*k)+t*D[1]


def project(cam,e,n,h,box):
    p=cam.project(e,n,h,min_margin=64.)
    y0,y1,x0,x1=box
    x,y=p.sample,p.line
    check(p.valid.all() and p.margin.min()>=64 and x.min()>=x0 and x.max()<=x1-1 and
          y.min()>=y0 and y.max()<=y1-1, "support")
    return x,y


def corners(x,y,box):
    """Cartesian floor/ceil. Integer hits collapse by identity; no sentinel pixels."""
    y0,_,x0,_=box
    i,j=np.floor(x).astype(np.int32)-x0,np.floor(y).astype(np.int32)-y0
    u,v=np.ceil(x).astype(np.int32)-x0,np.ceil(y).astype(np.int32)-y0
    return ((j,i),(j,u),(v,i),(v,u))


def span(v):
    return [math.floor(v.min()),math.ceil(v.max())]


def clearance(bands,k,w,lines):
    gap=[]
    for track in range(2):
        lo,hi=lines[track]
        gap.append(min(max(lo-b,beg-hi)-1 for j in KS if abs(j-k)>1
                       for beg,b in [bands[stem(j,w)]["lines"][track]]))
    check(min(gap)>=0, "training overlap")
    return gap


def train(cams):
    """E034 validation of spans via extremal h endpoints; folds from archived joint peaks."""
    rows={(int(r["k"]),int(r["width_m"])):r for r in trials(34) if r["method"]=="I"}
    bands,peaks={},{}
    for k,w in JOBS:
        doc=panel(34,k,w)
        check(doc["k"]==k and doc["width"]==w and
              np.max(abs(doc["direction"]-D))<1e-15,"transverse direction")
        ends=np.array(limits()[k])/8
        check([s["t"] for s in doc["rows"]]==list(range(-48,49)), "training offsets")
        peaks[k,w]=[p[2] if p else -1. for rec in doc["rows"] for p in [rec["peak"][0][0]]]
        out=[]
        for i,cam in enumerate(cams):
            pos=[position(k,w,t) for t in (range(-48,49) if i else [0])]
            x,y=np.array(pos).transpose(1,0,2)
            _,line=project(cam,x[:,None,:],y[:,None,:],ends[None,:,None],boxes(k)[i]["bounds"])
            target=[p["lines"] for p in doc["rows"]] if i else [doc["lines"]]
            check([span(l) for l in line]==target,"E034 envelopes",k,w,i)
            # Distance of any extremum defining a row bound to its nearest integer.
            ext=np.stack([line.min((1,2)),line.max((1,2))])
            out.append((span(line),float(abs(ext-np.rint(ext)).min())))
        bands[stem(k,w)]=dict(lines=[a for a,b in out],edge_slack=min(b for a,b in out))
    for k,w in JOBS:
        fold=[peaks[j,w] for j in KS if abs(j-k)>1]
        v=[statistics.median(x) for x in zip(*fold)]
        t=min(range(-48,49),key=lambda z:(-v[z+48],abs(z),z))
        old=rows[k,w]
        b=bands[stem(k,w)]
        gaps=clearance(bands,k,w,b["lines"])
        check(int(old["hold_tau"])==t and abs(float(old["hold_objective"])-v[t+48])<1e-9
              and int(old["train"])==len(fold) and int(old["hold_ties"])==v.count(v[t+48])
              and gaps==[int(old["gap_rows_a1"]),int(old["gap_rows_a2"])],"fold",k,w)
        b.update(t=t,train=len(fold),gap=gaps)
    return bands
