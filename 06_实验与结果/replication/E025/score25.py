"""Frozen scores. Use independent direct residuals and a direct nine-point footprint."""
from collections import Counter
import csv
from io import StringIO
from math import isfinite
import numpy as np
from scipy.stats import beta
from predict25 import METHODS,encode,require,sha,unpack

FAMILIES=("smooth","crater","rim","rough")
CONDITIONS=("nominal","middle","stress")
THETA=dict(zip(CONDITIONS,(0.,.5,1.)))
ROBUST=("guard","tent","calibrated","control")
NOMINAL=("single","paired")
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


def scene(k,grp,t,raw):
    out,info=unpack(raw)
    regime=t["regime"]
    theta=THETA[regime]
    x=t["x"]
    require(np.array_equal(out["raw"],t["y"]),"source")
    z=np.stack([out[m] for m in METHODS])
    loss=direct(z-x)
    detrended=detrend(x)
    norm=(detrended*detrended).sum()
    require(norm>0. and np.isfinite(loss).all() and min(loss[1])>0,"positive baseline")
    shape=(detrend(z)*detrended).sum(axis=(1,2))/norm
    lo,hi=info["region"]
    require(0<=lo<=hi<=1 and np.isfinite(shape).all(),"region")
    rows=[]
    for j,m in enumerate(METHODS):
        dv=loss[1]-loss[j]
        useful=bool((dv>=.01*loss[1]).all() and min(dv)>1.e-8)
        worse=bool(min(dv)<-DELTA)
        note=info["notes"].get(m)
        lb0=lb1=action=gap=""
        if note is not None:
            w=note["weights"]
            lb0,lb1=note["lb"]
            require(len(w)==5 and all(isfinite(v) and v>=0. for v in w) and sum(w)<=1.+1e-12 and
                    isfinite(lb0) and isfinite(lb1),"weight domain")
            action=int(max(w)>0.)
            if not action:
                require(np.array_equal(out[m],out["plane"]) and lb0==0. and lb1==0.,"stop")
            else:
                require(min(lb0,lb1)>0.,"weak move")
            if m in ROBUST or (m in NOMINAL and theta==0):
                gap=int(max(lb0-dv[0],lb1-dv[1])>DELTA)
        row=dict(case=k,group=grp,family=t["family"],regime=regime,method=m,
                 h=loss[j,0],d=loss[j,1],gain_h=dv[0],gain_d=dv[1],shape=shape[j],
                 useful=int(useful),worse=int(worse),action=action,gap=gap,
                 lb_h=lb0,lb_d=lb1,lo=lo,hi=hi,miss=int(not lo<=theta<=hi))
        rows.append(row)
    return rows,dict(weights={m:n["weights"] for m,n in info["notes"].items()})


def paired(rows,k,j):
    gain=[r["group"] for r in rows if r[k]>r[j]]
    lost=[r["group"] for r in rows if r[k]<r[j]]
    return dict(gained=gain,lost=lost,net=len(gain)-len(lost),ties=len(rows)-len(gain)-len(lost))


def summarize(rows):
    from math import fsum
    n=len(rows)
    return dict(n=n,useful=sum(r["useful"] for r in rows),worse=sum(r["worse"] for r in rows),
                **{k:sum(r[k] for r in rows) if rows[0][k]!="" else None for k in ("action","gap")},
                **{k:fsum(float(r[k]) for r in rows)/n for k in ("h","d","gain_h","gain_d","shape")})


def group_scores(rows,n):
    require(len(rows)==n*12*len(METHODS),"row count")
    s={(r["group"],r["family"],r["regime"],r["method"]):r for r in rows}
    require(len(s)==len(rows),"duplicates")
    tally=[]
    for g in range(n):
        def cell(f,r,m):
            return s[g,f,r,m]
        item={"group":g}
        for c in CONDITIONS:
            item[c+"_failure"]=int(any(cell(f,c,m)["worse"] or cell(f,c,m)["gap"]
                                        for f in FAMILIES for m in ROBUST))
            item[c+"_miss"]=int(any(cell(f,c,"calibrated")["miss"] for f in FAMILIES))
        for m in METHODS:
            nonflat=sum(cell(f,c,m)["useful"] for f in FAMILIES[1:] for c in CONDITIONS[1:])
            item[m+"_count"]=nonflat
            item[m+"_relief"]=int(nonflat>=2)
            item[m+"_all"]=int(any(cell(f,"stress",m)["useful"] for f in FAMILIES))
            item[m+"_steep"]=int(any(cell(f,"stress",m)["useful"] for f in FAMILIES[1:]))
        tally.append(item)
    return tally


def summarize_all(rows,n,dev):
    groups=group_scores(rows,n)
    fails=sum(r["stress_failure"] for r in groups)
    upper=1.0 if fails==n else float(beta.ppf(.95,fails+1,n-fails))
    relief={m:sum(r[m+"_relief"] for r in groups) for m in METHODS}
    stress={m:sum(r[m+"_all"] for r in groups) for m in METHODS}
    h3=paired(groups,"calibrated_relief","control_relief")
    h4=paired(groups,"calibrated_all","guard_all")
    smooth_only=[g for g in h4["gained"] if not groups[g]["calibrated_steep"]]
    passed=None if dev else dict(H1=upper<=.05,H2=relief["calibrated"]>=32,
                                H3=h3["net"]>=8,H4=h4["net"]>=8)
    details={}
    for c in CONDITIONS:
        rr=[r for r in rows if r["regime"]==c]
        details[c]=dict(failure_groups=sum(r[c+"_failure"] for r in groups),
            miss_groups=sum(r[c+"_miss"] for r in groups),
            **{f:{m:summarize([r for r in rr if r["method"]==m and
               (f=="all" or r["family"]==f)]) for m in METHODS} for f in ("all",*FAMILIES)})
    summary=dict(id="E025",split="development" if dev else "evaluation",n=n,scenes=n*12,
                 rows=len(rows),failures=fails,upper=upper,relief=relief,stress=stress,
                 kernel=h3,calibration=h4,smooth_only=smooth_only,passed=passed,details=details)
    return groups,summary


def reports(items,folder,signatures,dev):
    n=4 if dev else 64
    rows=[]
    weights=[]
    for k,(g,t) in sorted(items.items()):
        raw=(folder/(k+".bin")).read_bytes()
        require(sha(raw)==signatures[k],"prediction digest")
        part,c=scene(k,g,t,raw)
        rows.extend(part)
        for m,values in c["weights"].items():
            weights.append(dict(case=k,method=m,**dict(zip(("w0","w1","w2","w3","w4"),values))))
    rows.sort(key=lambda r:(r["group"],r["family"],r["regime"],r["method"]))
    groups,summary=summarize_all(rows,n,dev)
    return {"scenes.csv":table(rows),"weights.csv":table(weights),
            "trials.csv":table(groups),"summary.json":encode(summary)}
