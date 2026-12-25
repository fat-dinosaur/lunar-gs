"""Registered synthetic single-sheet grid, including all positions and ablations."""
import argparse
import csv
from functools import lru_cache
import hashlib
import itertools
import json
from math import fsum
from pathlib import Path
import time

import numpy as np

from camera import Camera, lattice, material, area_nodes, Controls, CONTROL, PHASE, STEPS
from moment import MODES, Stencil, Rejected

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/"local/04_训练输出/E015"
METHODS=CONTROL+MODES
KEYS=("surface","camera","motion","phase","h")
STATS=("active","minimum","negative","effective","sensitivity","partition","tangent_sum",
       "residual","condition","steps")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path,rows):
    with path.open("x",encoding="ascii",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(path,data):
    with path.open("x",encoding="ascii",newline="\n") as f:
        f.write(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")


@lru_cache(maxsize=18)
def nodes(h):
    x=lattice(h)
    return x,material(x)[0],tuple(area_nodes(h))


def query(cam,h,q,t=0.,fixed=None):
    g,c,_=nodes(h)
    if fixed is None:
        projected=cam.project(g,t)
        controls=Controls(g,projected,h)
    else:
        projected,controls=fixed
    X,dX,y,raw=cam.truth(q,h,t)
    output={"target":y,"sharp":raw}
    diag={}
    errors={}
    def add(m,f):
        output[m]=np.array(f.apply(c))
        diag[m]=f.diagnostics(h)
    for key,control in controls.evaluate(q,X,dX):
        add(key,control)
    try:
        st=Stencil(projected[0],projected[1],q,h)
    except Rejected as e:
        errors.update((m,str(e)) for m in MODES)
    else:
        for m in MODES:
            try:
                add(m,st.fit(m))
            except Rejected as e:
                errors[m]=str(e)
    return output,diag,errors


def table(y,diag,errors,keys,group):
    for m in METHODS:
        ref,raw=y["target"],y["sharp"]
        pred=y.get(m,[None,None])
        yield dict(**keys,group=group,method=m,failure=errors.get(m,""),
                   target=ref[0],response=ref[1],sharp=raw[0],raw_response=raw[1],
                   estimated=pred[0],derivative=pred[1],
                   **diag.get(m,dict.fromkeys(STATS)))


def evaluate(s,ang,v,h):
    g,c,area=nodes(h)
    cam=Camera(s,ang,v)
    proj=cam.project(g)
    fixed=proj,Controls(g,proj,h)
    rows=[]
    for p,phase in enumerate(PHASE):
        keys=dict(surface=s,camera=ang,motion=v,phase=p,h=h)
        q=cam.project(np.array(phase)*h)[0]
        rays=[]
        central=None
        for offset,w in area:
            y,diag,errors=query(cam,h,q+offset,fixed=fixed)
            if np.all(offset==0):
                central=(y,diag,errors)
            rays.append((w,y,diag,errors))
        rows.extend(table(*central,keys,"center"))
        common=set.intersection(*(set(y) for w,y,d,e in rays))
        ym={k:sum(w*y[k] for w,y,_,_ in rays) for k in common}
        em={k:value for w,y,d,e in rays for k,value in e.items()}
        # A minimum is the worst local minimum. Other diagnostics use node maxima.
        dm={m:{k:(min if k=="minimum" else max)(d[m][k] for w,y,d,e in rays)
               for k in STATS} for m in common.intersection(METHODS)}
        rows.extend(table(ym,dm,em,keys,"area"))
    return rows


def fd_rows():
    out=[]
    for v,h in itertools.product(range(3),STEPS):
        cam=Camera(1,2,v)
        q=cam.project(h*np.array(PHASE[2]))[0]
        dt=1.e-5*h
        (a,_,u),(y,_,b),(c,_,e)=[query(cam,h,q,t) for t in (-dt,0.,dt)]
        if u or b or e:
            raise ValueError((u,b,e))
        for m in ("target","sharp",*METHODS):
            fd=(c[m][0]-a[m][0])/(2*dt)
            out.append(dict(motion=v,h=h,method=m,analytic=y[m][1],fd=fd,
                            absolute=abs(y[m][1]-fd)))
    return out


def stat(x):
    values=np.abs(x)
    return dict(rmse=float(np.sqrt(np.mean(x*x))),median=float(np.median(values)),
                q95=float(np.quantile(values,.95)),maximum=float(values.max()))


def summarize(rows):
    by={}
    for x in rows:
        by.setdefault((x["group"],float(x["h"]),x["method"]),[]).append(x)
    table=[]
    for mode,h,m in itertools.product(("center","area"),STEPS,METHODS):
        cases=by[mode,h,m]
        ok=[x for x in cases if not x["failure"]]
        if len(cases)!=216:
            raise ValueError("incomplete grid")
        base=dict(group=mode,h=h,method=m,n=len(cases),failures=len(cases)-len(ok))
        for k in STATS:
            vals=[float(x[k]) for x in ok]
            base[k]=(min if k=="minimum" else max)(vals,default=None)
        base["negative_count"]=sum(float(x["negative"])>0 for x in ok)
        for objective in ("smooth","sharp"):
            refs=("target","response") if objective=="smooth" else ("sharp","raw_response")
            for i,k in enumerate(("estimated","derivative")):
                calc=np.array([float(x[k]) for x in ok])
                true=np.array([float(x[refs[i]]) for x in ok])
                nz=np.abs(true)>1.e-10
                table.append(dict(**base,truth=objective,quantity=k,
                    near_zero=int((~nz).sum()),opposite=int(((calc*true<0)&nz).sum()),
                    **(stat(calc-true) if ok else dict.fromkeys(("rmse","median","q95","maximum")))))
    return table


def rates(table):
    out=[]
    for mode,ref,k,m in itertools.product(("center","area"),("smooth","sharp"),
                                          ("estimated","derivative"),METHODS):
        seq=[x for x in table if (x["group"],x["truth"],x["quantity"],x["method"])==
             (mode,ref,k,m)]
        assert [u["h"] for u in seq]==list(STEPS)
        failures=sum(x["failures"] for x in seq)
        order=None
        if not failures and all(v["rmse"]>0 for v in seq[-3:]):
            order=float(np.polyfit(np.log(STEPS[-3:]),np.log([u["rmse"] for u in seq[-3:]]),1)[0])
        out.append(dict(group=mode,truth=ref,quantity=k,method=m,failures=failures,
                        order=order,final=seq[-1]["rmse"],max_condition=max(
                        (u["condition"] for u in seq if u["condition"] is not None),default=None),
                        sign_errors=sum(u["opposite"] for u in seq),
                        near_zero=sum(u["near_zero"] for u in seq)))
    return out


def decide(order):
    cells={(r["quantity"],r["method"]):r for r in order if r["group"]=="center" and
            r["truth"]=="smooth"}
    v,d=cells["estimated","positive"],cells["derivative","positive"]
    return dict(complete=v["failures"]==0 and d["failures"]==0,
                value=(v["order"] or 0)>=3.6,
                derivative=(d["order"] or 0)>=2.6,
                relative=all(d["final"] is not None and d["final"]<cells["derivative",m]["final"]
                             for m in ("ellipse","ray")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=parser.parse_args()
    if not args.name.isidentifier():
        raise ValueError("name")
    out=RUN/args.name
    out.mkdir(parents=True,exist_ok=False)
    sources={p:sha(HERE/p) for p in ("moment.py","study.py","camera.py","grid.md","ablation.md")}
    start=time.monotonic()
    fd=fd_rows()
    write_csv(out/"fd.csv",fd)
    err=max(r["absolute"] for r in fd)
    if err>=1.e-6:
        raise ArithmeticError(("finite differences",err))
    print("FD",len(fd),err,flush=True)
    jobs=list(itertools.product(range(3),range(3),range(3),STEPS))
    if args.workers>1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.workers) as pool:
            records=pool.starmap(evaluate,jobs,chunksize=1)
    else:
        records=[evaluate(*k) for k in jobs]
    data=[x for block in records for x in block]
    assert len(data)==2*1080*len(METHODS)
    table=summarize(data)
    order=rates(table)
    files=["fd.csv"]
    for p,r in (("trials.csv",data),("summary.csv",table),("rates.csv",order)):
        write_csv(out/p,r)
        files.append(p)
    result=dict(sources=sources,outputs={n:sha(out/n) for n in files},
                rows=len(data),fd_count=len(fd),fd_max=err,criteria=decide(order))
    report(out/"receipt.json",result)
    print("seconds",time.monotonic()-start,result["criteria"],flush=True)
    for r in order[:2*len(METHODS)]:
        print(*(r[k] for k in ("quantity","method","failures","order","final","sign_errors")))


if __name__=="__main__":
    main()
