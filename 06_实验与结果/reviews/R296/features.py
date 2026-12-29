"""Fixed photo diagnostics on 9 x 9 windows, no change to any prediction."""
from pathlib import Path
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from source import station, check, parser, HERE, SHAPE

PROFILES = {"main":(64,4090,4,2,.60),"loose":(32,4095,3,1,.4),"tight":(128,4000,6,3,.8)}
SCENARIOS = ("main","loose","tight","left","self","right1","dim270","bright270")
BITS = {"sat":1,"dark":2,"low_sd":4,"low_gx":8,"low_corr":16,"full_code":32,
        "center_dark":64,"missing":128}
REASONS = ("missing","sat","dark","low_sd","low_gx","low_corr","strong")
WEAK = sum(list(BITS.values())[:5])
TABLE = np.array([next((j for j,t in enumerate(REASONS[:-1]) if i&BITS[t]),6)
                  for i in range(256)],dtype="u1")
OFF = (np.arange(-4,5)[:,None]*SHAPE[1]+np.arange(-4,5)).reshape(1,-1)
DIM = {"dim270":.5,"bright270":2}
CACHE = HERE.parents[2]/"local"/"R296"


def strong(flags):
    return flags&(WEAK+BITS["missing"])==0


def summary(raw,I):
    centered = I-I.mean(axis=1,keepdims=True)
    var = np.einsum("ij,ij->i",centered,centered)/81
    grad = np.diff(I.reshape(-1,9,9),axis=2).reshape(-1,72)
    gx2 = np.einsum("ij,ij->i",grad,grad)/72
    # Fifth brightest point suffices for all prescribed near-saturation checks.
    level = np.partition(raw,-5,axis=1)[:,-5].copy()
    return (raw.mean(axis=1),level,var,gx2,raw.max(axis=1),raw[:,40].copy()),centered


def combine(L,R):
    l,i = L
    r,j = R
    var = l[2]*r[2]
    top = np.einsum("ij,ij->i",i,j)/81
    ncc = np.divide(top,np.sqrt(var),out=np.full_like(top,-2),where=var>0)
    return (np.minimum(l[0],r[0]),np.maximum(l[1],r[1]),np.minimum(l[2],r[2]),
            np.minimum(l[3],r[3]),np.maximum(l[4],r[4]),np.minimum(l[5],r[5]),ncc)


def classify(values,ok,profile="main"):
    mean,sat,var,gx2,full,center,*rho = values
    black,cut,sd,gx,c = PROFILES[profile]
    f = ((sat>=cut).astype("u1") + 2*(mean<=black).astype("u1") + 4*(var<sd*sd).astype("u1")
         + 8*(gx2<gx*gx).astype("u1") + 32*(full>=4095).astype("u1") + 64*(center<=black).astype("u1"))
    if rho:
        f |= 16*(rho[0]<c).astype("u1")
    return np.where(ok,f,128).astype("u1")


def prepare(lamp,x,y,dref,own,scale=1.,plain=True):
    h,w = SHAPE
    check(x.shape==y.shape==dref.shape and x.ndim==1,"coordinates")
    inside = (y>=4)&(y<h-4)&(x>=4)&(x<w-4)
    lin = y*w+x
    idL = np.where(inside,lin,5*w+5)[:,None]+OFF
    good = inside&np.all(lamp.vl.ravel()[idL],axis=1)
    # Gain before clipping, square root and interpolation.
    rawmap = np.minimum(4095.,scale*np.arange(4096))
    imap = np.rint(255*np.sqrt(rawmap/4095.))
    lv = lamp.left.ravel()[idL]
    L = summary(rawmap[lv],imap[lv])
    out = {"left":classify(L[0],good)} if plain else {}
    for name,shift in ([("main",dref),("right1",dref-1),("self",own)]
                       if plain else [("scaled",dref)]):
        rx = x-shift
        # A point with integer coordinate has just one positive-weight support sample.
        ok = good & np.isfinite(rx) & (rx>=4)&(rx<=w-5)
        rx = np.where(ok,rx,5)
        base = np.floor(rx).astype(np.intp)
        alpha = (rx-base)[:,None]
        i0 = (y.clip(4,h-5)*w+base)[:,None]+OFF
        i1 = i0+(alpha>0)
        ok &= np.all(lamp.vr.ravel()[i0]&lamp.vr.ravel()[i1],axis=1)
        a,b = lamp.right.ravel()[i0],lamp.right.ravel()[i1]
        sample = lambda lookup:lookup[a]+alpha*(lookup[b]-lookup[a])
        stats = combine(L,summary(sample(rawmap),sample(imap)))
        out[name] = classify(stats,ok)
        if name=="main":
            for key in ("loose","tight"):
                out[key] = classify(stats,ok,key)
    return out


def subset(a):
    i,j = a.lamps
    return (i.layer==1)|(j.layer==1)|(a.band&(i.layer>0)&(j.layer>0))


def flags(a,ii,batch=4096):
    results = np.full((len(SCENARIOS),2,len(a.idx)),128,dtype="u1")
    for t,lamp in enumerate(a.lamps):
        for lo in range(0,len(ii),batch):
            take = ii[lo:lo+batch]
            xyz = (a.x[take],a.y[take],a.dr[take],lamp.d[take])
            r = prepare(lamp,*xyz)
            for name,scale in DIM.items():
                r[name] = prepare(lamp,*xyz,scale,False)["scaled"] if t==1 else r["main"]
            for h,name in enumerate(SCENARIOS):
                results[h,t,take] = r[name]
    return results


def key(a):
    return CACHE/(a.s+"_flags.npy")


def cache(a):
    return flags(a,np.flatnonzero(subset(a)))


def retrieve(a):
    f = np.load(key(a),allow_pickle=False)
    check(f.shape==(len(SCENARIOS),2,len(a.idx)) and f.dtype==np.uint8,"flags")
    return dict(zip(SCENARIOS,f,strict=True))


if __name__=="__main__":
    args = parser().parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    for s in "ABC":
        a = station(args,s)
        v = cache(a)
        path = key(a)
        if args.create and not path.exists():
            with path.open("xb") as out:
                np.save(out,v,allow_pickle=False)
        check(np.array_equal(v,np.load(path,allow_pickle=False)),s,"local diagnostics")
        print(s,int(subset(a).sum()),sha256(v.tobytes()).hexdigest()[:16])
        del a,v
