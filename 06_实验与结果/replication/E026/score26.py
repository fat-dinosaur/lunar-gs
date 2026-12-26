"""Frozen scores. Use independent direct residuals and a direct nine-point footprint."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'reviews/R105'))
from shape import summarise as morphology
import csv
from io import StringIO
from math import isfinite
import numpy as np
from scipy.stats import beta, binomtest
from predict26 import METHODS,encode,require,sha,unpack

FAMILIES=("smooth","crater","rim","rough")
CONDITIONS=("nominal","middle","stress")
THETA=dict(zip(CONDITIONS,(0.,.5,1.)))
ROBUST=("guard","calibrated","control","full","segment","no_phase")
DELTA=1.e-10


def table(rows):
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def detrend(z):
    coords=np.arange(-32,33,dtype=float)
    avg=z.mean(axis=(-2,-1),keepdims=True)
    norm=float(coords@coords)*65.
    u,v=coords[None,:],coords[:,None]
    a=(z*u).sum(axis=(-2,-1),keepdims=True)/norm
    b=(z*v).sum(axis=(-2,-1),keepdims=True)/norm
    return z-avg-u*a-v*b


def direct(z):
    p=detrend(z)
    c=sum(p[...,i:i+63,j:j+63] for i in range(3) for j in range(3))/9.
    h=c[...,4:]-c[...,:-4]
    v=c[...,4:,:]-c[...,:-4,:]
    axes=(-2,-1)
    return np.stack(((p*p).mean(axis=axes),
                     ((h*h).sum(axis=axes)+(v*v).sum(axis=axes))/7434.),axis=-1)



def inner(z):
    p=detrend(z)
    c=sum(p[...,i:i+63,j:j+63] for i in range(3) for j in range(3))/9.
    h=c[...,4:]-c[...,:-4]
    v=c[...,4:,:]-c[...,:-4,:]
    r,s=np.indices((65,65))-32
    m=r*r+s*s<=16**2
    # Centres of the averaged maps run from 1 through 63. Edge midpoints
    # skip two more pixels at either end of the differenced axis.
    t=np.concatenate((h[...,m[1:-1,3:-3]],v[...,m[3:-3,1:-1]]),axis=-1)
    return np.stack(((p[...,m]**2).mean(axis=-1),(t*t).mean(axis=-1)),axis=-1)


def wins(base,trial):
    gain=base-trial
    return bool((gain>=.01*base).all() and (gain>1.e-8).all())


def scene(k,grp,t,raw):
    out,info=unpack(raw)
    regime=t["regime"]
    theta=THETA[regime]
    x=t["x"]
    require(np.array_equal(out["raw"],t["y"]),"source")
    z=np.stack([out[m] for m in METHODS])
    loss=direct(z-x)
    core=inner(z-x)
    shapes=[morphology(x,v) for v in z]
    a=shapes[1]["truth_detail_rms_m"]
    b=np.array([s["aligned_detail_m"] for s in shapes])
    u=np.array([s["unmatched_rms_m"] for s in shapes])
    detail=np.column_stack(((b-a)**2,[s["detail_rmse_m"]**2 for s in shapes]))
    require(np.all(np.isfinite([loss,core,detail])) and a>0. and
            np.all(detail[:,1]<=loss[:,0]+1.e-10) and
            np.allclose(detail[:,0]+u*u,detail[:,1],rtol=1.e-12,atol=1.e-14),"loss contract")
    lo,hi=info["region"]
    require(0<=lo<=hi<=1 and info["notes"]["full"]["interval"]==[lo,hi],"region")
    rows=[]
    meta=[]
    for j,m in enumerate(METHODS):
        dv=loss[1]-loss[j]
        useful=wins(loss[1],loss[j])
        worse=bool(min(dv)<-DELTA)
        amp_worse=bool(detail[j,0]-detail[1,0]>1.e-8)
        strict=bool(amp_worse and 0<=b[j]<b[1]<=a)
        note=info["notes"].get(m)
        lb0=lb1=action=gap=""
        if note is not None:
            w=note["weights"]
            lb0,lb1=note["lb"]
            width=5 if m in ("calibrated","control","guard") else 7 if m=="no_phase" else 8
            require(len(w)==width and all(isfinite(v) and v>=0 for v in w) and sum(w)<=1.+1e-12
                    and isfinite(lb0) and isfinite(lb1),"weights")
            action=int(max(w)>0.)
            if not action:
                require(np.array_equal(z[j],out["plane"]) and lb0==0. and lb1==0.,"stop")
            else:
                require(min(lb0,lb1)>0.,"weak move")
            if m in ROBUST or m==regime:
                gap=int(max(lb0-dv[0],lb1-dv[1])>DELTA)
            waves=note.get("waves",[])
            meta.append(dict(case=k,method=m,waves="|".join(map(str,waves)),
                             **{f"w{i}":w[i] if i<width else "" for i in range(8)}))
        rows.append(dict(case=k,group=grp,family=t["family"],regime=regime,method=m,
            h=loss[j,0],d=loss[j,1],gain_h=dv[0],gain_d=dv[1],
            inner_h=core[j,0],inner_d=core[j,1],a=a,b=b[j],c=u[j],p=detail[j,0],l=detail[j,1],
            useful=int(useful),central=int(useful and wins(core[1],core[j])),
            shape=int(useful and wins(detail[1],detail[j])),worse=int(worse),
            amp_worse=int(amp_worse),strict=int(strict),lossy=int(useful and strict),
            action=action,gap=gap,lb_h=lb0,lb_d=lb1,lo=lo,hi=hi,miss=int(not lo<=theta<=hi)))
    return rows,meta


def paired(rows,k,j):
    gain=[r["group"] for r in rows if r[k]>r[j]]
    lost=[r["group"] for r in rows if r[k]<r[j]]
    return dict(gained=gain,lost=lost,net=len(gain)-len(lost),ties=len(rows)-len(gain)-len(lost))


def summarize(rows):
    from math import fsum
    n=len(rows)
    return dict(n=n,
        **{k:sum(r[k] for r in rows) if all(r[k]!="" for r in rows) else None
           for k in ("useful","central","shape","worse","amp_worse","strict","lossy","action","gap","miss")},
        **{k:fsum(float(r[k]) for r in rows)/n
           for k in ("h","d","gain_h","gain_d","inner_h","inner_d","a","b","c","p","l")})


def group_scores(rows,n):
    require(len(rows)==n*12*len(METHODS),"row count")
    s={(r["group"],r["family"],r["regime"],r["method"]):r for r in rows}
    require(len(s)==len(rows),"duplicates")
    tally=[]
    for g in range(n):
        item={"group":g}
        for c in CONDITIONS:
            cells=[s[g,f,c,"full"] for f in FAMILIES]
            item[c+"_failure"]=int(any(v["worse"] or v["gap"] for v in cells))
            item[c+"_miss"]=int(any(v["miss"] for v in cells))
        for m in METHODS:
            cells=[s[g,f,c,m] for f in FAMILIES[1:] for c in CONDITIONS[1:]]
            for key in ("useful","central","shape"):
                cnt=sum(v[key] for v in cells)
                item[m+"_"+key+"_count"]=cnt
                item[m+"_"+key]=int(cnt>=2)
            item[m+"_lossy"]=sum(v["lossy"] for v in cells)
        tally.append(item)
    return tally


def summarize_all(rows,n,dev):
    groups=group_scores(rows,n)
    fails=sum(r["stress_failure"] for r in groups)
    upper=1.0 if fails==n else float(beta.ppf(.95,fails+1,n-fails))
    votes={key:{m:sum(r[m+"_"+key] for r in groups) for m in METHODS}
           for key in ("useful","central","shape")}
    pairs={m:paired(groups,"full_useful",m+"_useful") for m in ("calibrated","segment","no_phase")}
    h2=pairs["calibrated"]
    pos=len(h2["gained"])
    total=pos+len(h2["lost"])
    p=1. if total==0 else float(binomtest(pos,total,.5,alternative="greater").pvalue)
    passed=None if dev else dict(H1=upper<=.05,H2=votes["useful"]["full"]>=32 and h2["net"]>=16,
                H3=votes["central"]["full"]>=24,H4=votes["shape"]["full"]>=16,
                H5=pairs["segment"]["net"]>=8,H6=pairs["no_phase"]["net"]>=4)
    details={}
    for c in CONDITIONS:
        rr=[r for r in rows if r["regime"]==c]
        details[c]=dict(failure_groups=sum(r[c+"_failure"] for r in groups),
            miss_groups=sum(r[c+"_miss"] for r in groups),
            **{f:{m:summarize([r for r in rr if r["method"]==m and
               (f=="all" or r["family"]==f)]) for m in METHODS} for f in ("all",*FAMILIES)})
    relief={m:summarize([r for r in rows if r["regime"]!="nominal" and
                         r["family"]!="smooth" and r["method"]==m]) for m in METHODS}
    summary=dict(id="E026",split="development" if dev else "evaluation",n=n,scenes=n*12,
                 rows=len(rows),failures=fails,upper=upper,votes=votes,pairs=pairs,relief=relief,
                 sign=dict(gained=pos,discordant=total,p=p,
                           reject=None if dev or upper>.05 else p<=.05),
                 passed=passed,details=details)
    return groups,summary


def reports(items,folder,signatures,dev):
    n=4 if dev else 64
    rows=[]
    weights=[]
    for k,(g,t) in sorted(items.items()):
        raw=(folder/(k+".bin")).read_bytes()
        require(sha(raw)==signatures[k],"prediction digest")
        part,meta=scene(k,g,t,raw)
        rows.extend(part)
        weights.extend(meta)
    rows.sort(key=lambda r:(r["group"],r["family"],r["regime"],r["method"]))
    groups,summary=summarize_all(rows,n,dev)
    require(len(weights)==n*12*8,"weights")
    return {"scenes.csv":table(rows),"weights.csv":table(weights),
            "trials.csv":table(groups),"summary.json":encode(summary)}
