"""Post-disclosure, five frozen columns. Replay from small moments only."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","OMP_THREAD_LIMIT","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import csv
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(5)
RAYS=np.array([*I,*[(t*I[i]+(8-t)*I[j])/8 for i in range(5) for j in range(i) for t in range(1,8)],
               *[t*v+(1-t)*w for i,v in enumerate(I) for j,w in enumerate(I)
                 if i!=j for t in (1/16,1/64,1/256,1/1024)]])
assert RAYS.shape==(155,5)
EPS=1.e-13


def vertices(a):
    """Support k, k tight rows. Only a source of candidates, never proof by failure."""
    r,n=a.shape
    result=list(np.eye(n))
    for k in range(2,min(r,n)+1):
        for rows in combinations(range(r),k):
            for cols in combinations(range(n),k):
                m=a[np.ix_(rows,cols)]
                mat=np.vstack((m[1:]-m[0],np.ones(k)))
                try:
                    x=np.linalg.solve(mat,np.eye(k)[-1])
                except np.linalg.LinAlgError:
                    continue
                if x.min()>=-1.e-12:
                    w=np.zeros(n)
                    w[list(cols)]=np.maximum(0.,x)
                    result.append(w/w.sum())
    return np.array(result)


def finite(V,P,K,A,h,base,mse,amp):
    """An interior point of all four intervals, with explicit numerical slack."""
    z=V@P.T
    curv=np.einsum("ni,mij,nj->nm",V,K,V)
    p=z[:,:2]
    s=z[:,2]
    target=mse*base+1.e-12
    goal=amp+1.e-11
    disc=p*p-curv*target
    ok=(z.min(1)>0)&(curv.min(1)>0)&(disc.min(1)>0)
    with np.errstate(divide="ignore",invalid="ignore"):
        root=p+np.sqrt(np.maximum(0.,disc))
        low=np.maximum((target/root).max(1),A*goal/s)
        high=np.minimum(np.minimum((root/curv).min(1),1.),(2*h-A*goal)/s)
    ids=np.flatnonzero(ok&(low<high))
    if not len(ids):
        return ""
    i=ids[(high[ids]-low[ids]).argmax()]
    w=V[i]*(low[i]+high[i])/2
    gain=2*P[:2]@w-w@K@w
    j=P[2]@w
    assert (gain>mse*base).all() and min(j,2*h-j)>amp*A
    return dump(w)


def dump(a):
    return json.dumps(a.tolist(),separators=(",",":"))


def diagnose(r):
    c,g=np.asarray(r["C"]),np.asarray(r["G"])
    h,A,base=r["h"],r["A"],np.array(r["loss"])
    active=np.arange(5 if r["waves"] else 4)
    if len(active)==4:
        assert (c[:,4]==0).all() and (g[:,:,4]==0).all()
    scale=np.maximum(abs(c).max(axis=1),1.e-20)
    scaled=c/scale[:,None]
    candidates=vertices(scaled[:,active])
    v=np.zeros((len(candidates),5))
    v[:,active]=candidates
    v=np.concatenate((RAYS,v))
    slopes=v@c.T
    pos=(slopes.min(1)>EPS)&(h>EPS)
    res={k:r[k] for k in ("case","group","regime","family","action","why")}
    res.update(has_wave=int(bool(r["waves"])),single=int(pos[:5].any()),rays=int(pos[:155].any()),
               status="uncertain",w="",dual="",clearance="",gain_h="",gain_d="",dB="",amp="",
               gate="",onepct="",millimeter="",both="")
    if h<-EPS:
        res.update(status="midpoint_no",clearance=-h)
    elif pos.any():
        # Choose the conservative step on the ray with the largest minimum fractional gain.
        vpos=v[pos]
        z=slopes[pos]
        curv=np.einsum("ni,mij,nj->nm",vpos,g,vpos)
        assert curv.min()>0
        t=np.minimum(1.,np.minimum((z[:,:2]/curv).min(1),h/z[:,2]))*.999999
        gains=t[:,None]*(2*z[:,:2]-t[:,None]*curv)
        idx=np.argmax((gains/base).min(axis=1))
        w=vpos[idx]*t[idx]
        dh,dd=2*c[:2]@w-w@g@w
        jump=c[2]@w
        assert min(dh,dd,jump,2*h-jump)>0 and w.min()>=0 and w.sum()<=1.
        res.update(status="yes",w=dump(w),clearance=float(z[idx].min()),gain_h=dh,gain_d=dd,
                   dB=jump/A,amp=min(jump,2*h-jump)/A)
        for key,m,a in (("gate",0.,0.),("onepct",.01,0.),("millimeter",0.,.001),("both",.01,.001)):
            bb=base if key!="gate" else np.ones(2)
            res[key]=finite(vpos,c,g,A,h,bb,m if key!="gate" else 1e-8,a)
    else:
        u=vertices(-scaled[:,active].T)/scale
        u=u/u.sum(axis=1,keepdims=True)
        maximum=(u@c[:,active]).max(axis=1)
        j=maximum.argmin()
        if maximum[j]<-EPS:
            res.update(status="dual_no",dual=dump(u[j]),clearance=-maximum[j])
    return res


def main():
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("solve.py --record|--check")
    rows=[diagnose(json.loads(line)) for line in (HERE/"moments.jsonl").read_text("ascii").splitlines()]
    assert len(rows)==384 and all(r["status"]=="yes" for r in rows if r["action"])
    for regime in ("middle","stress","all"):
        for kind in ("crater","rim","rough","all"):
            a=[r for r in rows if not r["action"] and regime in (r["regime"],"all") and kind in (r["family"],"all")]
            print(regime,kind,len(a),*(sum(bool(r[key]) for r in a) for key in ("single","rays")),
                  *(sum(r["status"]==state for r in a) for state in ("yes","dual_no","midpoint_no","uncertain")),
                  *(sum(bool(r[key]) for r in a) for key in ("gate","onepct","millimeter","both")))
    path=HERE/"witness.csv"
    if sys.argv[1]=="--record":
        with path.open("x",encoding="ascii",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        with path.open(encoding="ascii",newline="") as f:
            for old,new in zip(csv.DictReader(f),rows,strict=True):
                for k in old:
                    if k in ("w","dual","onepct","millimeter","both","gate") and old[k]:
                        np.testing.assert_allclose(json.loads(old[k]),json.loads(new[k]),atol=1.e-11,rtol=0.)
                    elif isinstance(new[k],(float,np.floating)):
                        assert abs(float(old[k])-new[k])<1.e-12
                    else:
                        assert old[k]==str(new[k])
        print("witness replay OK")


if __name__=="__main__":
    main()
