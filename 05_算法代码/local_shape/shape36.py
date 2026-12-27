"""Anchored local height fields, with no learned or per-image constants."""
from pathlib import Path
from functools import lru_cache
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"04_月球数据/cross_track")]
import scan34 as s
from scan34 import np, require, PIDS, PARTS, SIDE, CODES, WINDOWS, WIDTHS

R34 = s.SOURCE/"E034"
TRIALS = R34.parents[1]/"records/E034/trials.csv"
MODELS = ("F", "T", "G", "P")
LEVELS = (0,-2,2,-4,4)
ANCHORS = s.ANCHORS/64.
ANCHORS.flags.writeable = False
NA = "NA"


@lru_cache(None)
def family():
    x,y = ANCHORS.T
    r = x*x+y*y
    features = dict(T=np.zeros_like(r), G=np.exp(-2*r), P=np.maximum(1.-r,0.)**2)
    rows,offsets = [],[]
    for a in LEVELS:
        for b in LEVELS:
            for d in LEVELS:
                for kind in (("G","P") if d else ("T",)):
                    z = a*x+b*y+d*features[kind]
                    t = np.rint(z*8).astype(np.int16)
                    require(np.max(np.abs(z-t/8))<=.062500000000001, "spacing")
                    rows.append((kind,a,b,d))
                    offsets.append(t)
    shifts = np.array(offsets)
    require(shifts.shape==(225,85) and np.max(abs(shifts))<=96 and
            len(np.unique(shifts,axis=0))==225 and not shifts[0].any(), "shape set")
    shifts.flags.writeable = False
    return tuple(rows),shifts


def models():
    rows,_=family()
    bids={c:[i for i,(m,a,b,d) in enumerate(rows) if m=="T" or m==c] for c in ("T","G","P")}
    bids={"F":[0],**bids}
    require([len(bids[c]) for c in MODELS]==[1,25,125,125],"models")
    return bids


def axis(k):
    all_h = s.grid(k)
    # E032 half-metres, complete exact endpoints not necessarily on this grid.
    fine = np.arange(np.ceil(8*all_h[0]),np.floor(8*all_h[-1])+1,dtype=np.int32)
    h = all_h[(all_h>=all_h[0]+12.) & (all_h<=all_h[-1]-12.)]
    idx = (8*h).astype(np.int32)-fine[0]
    require(np.array_equal(fine[idx]/8,h) and np.all(np.diff(idx)==4)
            and idx[0]>=96 and idx[-1]<len(fine)-96, "height domain")
    return fine/8,idx,h


@lru_cache(None)
def offsets():
    with TRIALS.open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    result = {(int(r["k"]),int(r["width_m"])):int(r["hold_tau"]) for r in rows if r["method"]=="I"}
    require(len(rows)==240 and len(result)==30 and set(result.values())=={-6,-5}, "E034 hold")
    return result


def previous(k,w):
    prior = json.loads(s.path(R34/"panels",k,w).read_bytes())
    return next(r for r in prior["rows"] if r["t"]==offsets()[k,w])


def separation(k,w,spans):
    # All training offsets of every retained window. Coordinates are global native line indices.
    gaps = []
    for j in WINDOWS:
        if abs(k-j)<=1:
            continue
        src = json.loads(s.path(R34/"panels",j,w).read_bytes())
        ranges = [src["lines"],[min(t["lines"][0] for t in src["rows"]),
                                max(t["lines"][1] for t in src["rows"])]]
        gaps.append([max(i-b,a-u)-1 for (i,u),(a,b) in zip(spans,ranges,strict=True)])
    mins = list(map(min,zip(*gaps)))
    require(min(mins)>=0, "training shares native lines")
    return mins


def readout(peaks,indices):
    """Pick by one training maximum only. Lexicographic order is the tie policy."""
    def select(j):
        group = [(i,peaks[i][j]) for i in indices if peaks[i][j]]
        if not group:
            return None
        i,g = max(group,key=lambda pair:pair[1][2])
        return dict(index=i,label=g[0],score=g[2],ties=sum(p[1] for _,p in group if p[2]==g[2]),
                    transfer=g[3] if j else None)
    return tuple(select(j) for j in (0,1,2))


def flatten(p):
    return [] if p is None else [p["label"],p["ties"],p["score"],p["transfer"]]


def path(folder,k,w):
    return folder/f"k{k+7:02d}_w{w:03d}.json"
