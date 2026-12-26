"""Registered screen grid scores. No fit, no removal of low-contrast cases."""
import csv
from itertools import product
import json
from math import fsum, isfinite, log2, sqrt
from statistics import median
from grid17 import RUN, METHODS, STEPS, sources, sha, write_csv, report


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="ascii",newline="") as f:
        return list(csv.DictReader(f,strict=True))


def norm(err):
    return sqrt(fsum(v*v for v in err)/len(err))


def rate(values):
    # Ordinary least squares last three log2 errors, sorted coarse to fine.
    a,b,c=values[-3:]
    if not all(v and v>0 for v in (a,b,c)):
        return None
    require(STEPS[-3]==2*STEPS[-2]==4*STEPS[-1],"nonuniform log stride")
    return (log2(a)-log2(c))/2


def layer(rows):
    good=[r for r in rows if not r["failure"]]
    n=len(good)
    require(len(rows)==72,"72 queries per level")
    out=dict(n=n,failures=len(rows)-n)
    if not n:
        return out
    def col(k):
        s=[float(r[k]) for r in good]
        require(all(map(isfinite,s)),k)
        return s
    y,j,u,v=map(col,("target","derivative","estimate","response"))
    dv=[a-b for a,b in zip(y,u)]
    dj=[a-b for a,b in zip(j,v)]
    out.update(value=norm(dv),response=norm(dj),max_value=max(map(abs,dv)),
               max_response=max(map(abs,dj)),near_zero=sum(abs(a)<=1e-10 for a in j),
               reversed=sum(abs(a)>1e-10 and a*b<0 for a,b in zip(j,v)),
               stalled=sum(abs(a)>1e-10 and b==0 for a,b in zip(j,v)),
               active_min=min(col("active")),active_max=max(col("active")),
               minimum=min(col("minimum")))
    for k in ("negative","tangent_mass","condition","steps","residual","derivative_residual",
              "constant","constant_jvp"):
        out[k]=max(map(abs,col(k)))
    return out


def scores(trials,fd):
    grid={}
    for row in trials:
        key=tuple(int(row[k]) for k in ("surface","camera","motion","phase","area"))+(
                  float(row["h"]),row["method"])
        require(key not in grid,"duplicate")
        grid[key]=row
    require(len(grid)==23760 and len(fd)==330,"table length")
    for a,c,t,x,b,h in product(range(3),range(3),range(3),range(8),range(2),STEPS):
        truth={tuple(grid[a,c,t,x,b,h,name][k] for k in ("target","derivative","low","high"))
               for name in METHODS}
        require(len(truth)==1,"truth drift")
    checks={}
    for r in fd:
        a,c,t,x,b=(int(r[k]) for k in ("surface","camera","motion","phase","area"))
        h,k=float(r["h"]),r["method"]
        require((a,c,x)==(1,2,2) and (t,b,h,k) not in checks,"fd request")
        err=None
        if not r["failure"]:
            err=abs(float(r["response"])-float(r["fd"]))
            require(r["response"]==grid[a,c,t,x,b,h,k]["response"] and
                    err==float(r["error"]) and isfinite(err),"fd consistency")
        checks[t,b,h,k]=err
    methods={}
    for k in METHODS:
        vals=[checks[t,b,h,k] for t,b,h in product(range(3),range(2),STEPS)]
        valid=[v for v in vals if v is not None]
        largest=max(valid,default=None)
        groups={}
        for t,b in product(range(3),range(2)):
            series=[layer([grid[a,c,t,x,b,h,k] for a,c,x in product(
                    range(3),range(3),range(8))]) for h in STEPS]
            groups[f"{t}_{b}"]=dict(levels=series,
                rates={col:rate([r.get(col) for r in series]) for col in ("value","response")},
                reversed=sum(r.get("reversed",0) for r in series),
                near_zero=sum(r.get("near_zero",0) for r in series),
                failures=sum(r["failures"] for r in series))
        methods[k]=dict(fd_max=largest,fd_valid=len(valid),layers=groups,
                        eligible=len(valid)==30 and largest<=1e-6 and
                        groups["0_1"]["failures"]+groups["0_0"]["failures"]==0)
    proposed=methods["positive5"]
    main=proposed["layers"]["0_1"]
    rates=main["rates"]
    h1=proposed["eligible"] and (rates["value"] or 0)>=5.5 and (rates["response"] or 0)>=4.5
    def last(k):
        return methods[k]["layers"]["0_1"]["levels"][-1]["response"]
    wins={}
    for k in ("sample","surface","moment_gauss","positive3","inv_cubic4","signed5"):
        wins[k]=proposed["eligible"] and methods[k]["eligible"] and (
            last("positive5")<=2*last(k) if k=="signed5" else last("positive5")<last(k))
    rows,steps=finite_steps(grid)
    h3=steps["positive5"]["full"]["pass90"]
    return dict(n=len(trials),fd=len(fd),spacing=list(STEPS),methods=methods,steps=steps,
                main=dict(h1=h1,h2=all(wins.values()),h3=h3,controls=wins)),rows


def finite_steps(grid):
    all_rows=[]
    stats={}
    for k in METHODS:
        stats[k]={}
        for mode in ("full","true_value","true_j","oracle"):
            details=[]
            for h in STEPS:
                errors=[]
                rev=0
                for a,c,sign in product(range(3),range(3),(-1,1)):
                    target=sign*.02*h
                    subset=[grid[a,c,0,x,1,h,k] for x in range(8)]
                    row=dict(method=k,mode=mode,h=h,surface=a,camera=c,sign=sign,
                             target=target,energy=None,step=None,rel=None,reversed=None,failure="")
                    if any(r["failure"] for r in subset):
                        row["failure"]="missing"
                    else:
                        y="target" if mode in ("true_value","oracle") else "estimate"
                        j="derivative" if mode in ("true_j","oracle") else "response"
                        q="low" if sign<0 else "high"
                        pairs=[(float(r[j]),float(r[q])-float(r[y])) for r in subset]
                        energy=fsum(u*u for u,v in pairs)
                        row["energy"]=energy
                        require(isfinite(energy),"energy")
                        if energy<=1.e-20:
                            row["failure"]="too_small"
                        else:
                            d=fsum(u*v for u,v in pairs)/energy
                            err=abs((d-target)/target)
                            require(isfinite(err),"step")
                            flip=int(d*target<=0)
                            row.update(step=d,rel=err,reversed=flip)
                            errors.append(err)
                            rev+=flip
                    all_rows.append(row)
                details.append(dict(n=len(errors),failed=18-len(errors),wrong_or_zero=rev,
                                    median=median(errors) if errors else None,
                                    worst=max(errors,default=None)))
            stats[k][mode]=dict(levels=details,n=sum(v["n"] for v in details),
                                worst=max((v["worst"] for v in details if v["n"]),default=None),
                                wrong_or_zero=sum(v["wrong_or_zero"] for v in details),
                                pass90=all(v["n"]==18 and v["wrong_or_zero"]==0 and
                                           v["worst"]<.25 for v in details))
    require(len(all_rows)==3960,"steps")
    return all_rows,stats


def compute(src,out):
    receipt=json.loads((src/"receipt.json").read_bytes())
    require(receipt["sources"]==sources() and receipt["outputs"]==
            {k:sha(src/k) for k in ("trials.csv","fd.csv")},"frozen source or table")
    stats,steps=scores(read(src/"trials.csv"),read(src/"fd.csv"))
    out.mkdir(exist_ok=False,parents=True)
    write_csv(out/"steps.csv",steps)
    report(out/"summary.json",stats)
    print(stats["main"])
    for k,v in stats["methods"].items():
        g=v["layers"]["0_1"]
        d=stats["steps"][k]["full"]
        print(k,*(round(x,3) for x in g["rates"].values()),"%.6g"%g["levels"][-1]["response"],
              "%.5g"%v["fd_max"],d["wrong_or_zero"],"%.6g"%d["worst"])


if __name__=="__main__":
    from argparse import ArgumentParser
    cli=ArgumentParser(allow_abbrev=False)
    cli.add_argument("source")
    cli.add_argument("out")
    args=cli.parse_args()
    require(args.source.isidentifier() and args.out.isidentifier(),"folders")
    compute(RUN/args.source,RUN/args.out)
