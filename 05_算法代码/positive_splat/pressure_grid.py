"""Exploratory matched-material tails, omission controls and phase estimates."""
from study import (RUN, STEPS, PHASE, Camera, Controls, nodes, Rejected, Stencil, write_csv,
                   sha, report, HERE, stat, itertools, np, argparse, time)
from camera import FREQ, BIAS, AMP
from moment import VAR
from phase_controls import fast, FAST

H=tuple(2.**-k for k in range(1,12))
NAMES=("positive","short","spline",*FAST)
QTY=("value","response","raw_value","raw_response")
DETAIL=("active","sensitivity","minimum","steps","condition","tangent_sum","partition","residual")


def diffs(g,X,h):
    # Use stable trigonometric differences, subtract the value at this center
    # as one scalar constant for the JVP. No derivative of the subtrahend.
    arg=X@FREQ.T+BIAS
    u=.5*((g-X)@FREQ.T)
    cm=(2*np.cos(arg+u)*np.sin(u))@AMP
    cm0=(np.sin(arg)*np.expm1(-.5*VAR*h*h*(FREQ*FREQ).sum(axis=1)))@AMP
    return cm,cm0


def evaluate(s,ang,v,h):
    g,mat,area=nodes(h)
    cam=Camera(s,ang,v)
    P=cam.project(g)
    controls=Controls(g,P,h)
    data=[]
    for i,phase in enumerate(PHASE):
        q=cam.project(np.array(phase)*h)[0]
        orders=area if h in STEPS else [(np.zeros(2),1.)]
        sample={k:[] for k in NAMES}
        for d,w in orders:
            Q=q+d
            X,dX,y,_=cam.truth(Q,h)
            c,c0=diffs(g,X,h)
            def get(k):
                if k=="spline":
                    return next(f for name,f in controls.evaluate(Q,X,dX) if name==k)
                if k in FAST:
                    return fast(P[0],P[1],Q,h,k)
                return Stencil(P[0],P[1],Q,h).fit(k)
            for name in NAMES:
                center=bool(np.all(d==0))
                try:
                    f=get(name)
                    raw=np.array(f.apply(mat))-y
                    val=np.array(f.apply(c))-np.array([c0,y[1]])
                    z=(np.r_[val,raw],f.diagnostics(h),"")
                except (Rejected,np.linalg.LinAlgError) as e:
                    z=(None,None,str(e))
                sample[name].append((center,w,*z))
        for name,values in sample.items():
            for domain in (("center","area") if h in STEPS else ("center",)):
                selected=[x for x in values if domain=="area" or x[0]]
                error=next((e for _,_,_,_,e in selected if e),"")
                row=dict(surface=s,camera=ang,motion=v,phase=i,h=h,group=domain,method=name,
                         failure=error,**dict.fromkeys((*QTY,*DETAIL)))
                if not error:
                    result=sum((w if domain=="area" else 1.)*x for _,w,x,_,_ in selected)
                    row.update(zip(QTY,result))
                    row.update({k:(min if k=="minimum" else max)(a[k] for _,_,_,a,_ in selected)
                                for k in DETAIL})
                data.append(row)
    return data


def group(rows):
    out=[]
    by={}
    for row in rows:
        key=(row["group"],float(row["h"]),row["method"])
        by.setdefault(key,[]).append(row)
    for mode,h,m in itertools.product(("center","area"),H,NAMES):
        if mode=="area" and h not in STEPS:
            continue
        cases=by[mode,h,m]
        if len(cases)!=216 or len({tuple(x[k] for k in ("surface","camera","motion","phase"))
                                  for x in cases})!=216:
            raise ValueError("trial keys")
        valid=[r for r in cases if not r["failure"]]
        for key in QTY:
            data=np.array([float(x[key]) for x in valid])
            raw=np.array([float(x["raw_"+key]) for x in valid]) if not key.startswith("raw") else data
            detail={k:(min if k=="minimum" else max)((float(x[k]) for x in valid),default=None)
                    for k in DETAIL}
            out.append(dict(group=mode,h=h,method=m,quantity=key,n=len(valid),
                failures=216-len(valid),**detail,
                **(stat(data) if len(valid) else dict.fromkeys(("rmse","median","q95","maximum"))),
                raw_change=(stat(data-raw)["rmse"] if len(valid) else None)))
    tail=[]
    for label,mode,steps in (("grid","center",STEPS),("extended","center",H),("grid","area",STEPS)):
        for k,m in itertools.product(QTY,NAMES):
            d=[x for x in out if (x["group"],x["method"],x["quantity"])==(mode,m,k)
               and x["h"] in steps]
            assert [x["h"] for x in d]==list(steps)
            valid=not any(x["failures"] or x["rmse"]<=0 for x in d)
            slope=float(np.polyfit(np.log(steps[-3:]),np.log([x["rmse"] for x in d[-3:]]),1)[0]) if valid else None
            tail.append(dict(length=label,group=mode,method=m,quantity=k,
                failures=sum(x["failures"] for x in d),order=slope,rmse=d[-1]["rmse"],
                raw_change=d[-1]["raw_change"]))
    return out,tail


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=ap.parse_args()
    if not args.run.isidentifier():
        raise ValueError("name")
    target=RUN/args.run
    target.mkdir(exist_ok=False,parents=True)
    start=time.monotonic()
    jobs=list(itertools.product(range(3),range(3),range(3),H))
    if args.workers==1:
        parts=[evaluate(*t) for t in jobs]
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.workers) as pool:
            parts=pool.starmap(evaluate,jobs,chunksize=1)
    rows=[x for p in parts for x in p]
    assert len(rows)==(11+5)*216*len(NAMES)
    table,tail=group(rows)
    out={}
    for name,t in (("errors.csv",rows),("grid.csv",table),("tail.csv",tail)):
        write_csv(target/name,t)
        out[name]=sha(target/name)
    sources={k:sha(HERE/k) for k in ("camera.py","moment.py","study.py","phase_controls.py",
                                      "pressure_grid.py","pressure.md")}
    report(target/"receipt.json",dict(rows=len(rows),counts=len(table),tails=len(tail),
                                     sources=sources,outputs=out))
    print(len(rows),sum(bool(x["failure"]) for x in rows),time.monotonic()-start)


if __name__=="__main__":
    main()
