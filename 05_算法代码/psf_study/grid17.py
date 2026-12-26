"""E017 full synthetic screen grid. No reference intersection enters fit()."""
import argparse
import itertools
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/"local/04_训练输出/E017"
DATA=ROOT/"04_月球数据"
ALG=ROOT/"05_算法代码"
sys.path[:0]=[str(ALG/"positive_splat"),str(ALG),str(DATA)]

import psf_baseline as inv
import psf_quadrature as quad
from screen_truth import reference
from study import write_csv,sha,report
from camera import Camera,PHASE,STEPS,material,lattice
import sample

METHODS=sample.SAMPLE+quad.METHODS+inv.METHODS
assert len(set(METHODS))==len(METHODS)==11
DIAG=("active","minimum","negative","tangent_mass","condition","steps","residual",
      "derivative_residual","constant","constant_jvp")


def sources():
    paths=[HERE/"grid17.py",HERE/"design.md",HERE/"sample.py",DATA/"screen_truth/__init__.py"]
    for sub,names in (("positive_splat",("camera","study","moment")),
                      ("psf_baseline",("__init__","inverse","detector")),
                      ("psf_quadrature",("__init__","_core"))):
        paths.extend(ALG/sub/(k+".py") for k in names)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def measure(name,proj,q,h,area,materials):
    model=sample if name in sample.SAMPLE else (inv if name in inv.METHODS else quad)
    try:
        k=model.fit(proj[0],proj[1],q,h,area=area,method=name)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError,quad.Rejected,inv.Rejected) as ex:
        msg=" ".join(str(ex).replace(","," ").replace('"',"").split())
        return dict(failure=msg or type(ex).__name__,estimate=None,response=None,
                    **dict.fromkeys(DIAG))
    vals=materials[k.index]
    pivot=vals[np.argmax(abs(k.w))]
    # Numerically common treatment of constant reproduction for all 11 estimators.
    delta=vals-pivot
    ans=dict(failure="",estimate=float(pivot+k.w@delta),response=float(k.dw@delta),
             active=len(vals),minimum=float(k.w.min()),negative=float(np.maximum(0.,-k.w).sum()),
             tangent_mass=float(h*abs(k.dw).sum()),condition=float(k.condition),steps=k.steps,
             residual=float(k.residual),derivative_residual=float(getattr(k,"tangent_residual",0.)),
             constant=abs(float(k.w.sum()-1)),constant_jvp=abs(float(h*k.dw.sum())))
    if not all(np.isfinite(v) for name,v in ans.items() if name!="failure"):
        raise ValueError("nonfinite result")
    return ans


def query(s,a,m,h):
    cam=Camera(s,a,m)
    g=lattice(h)
    P=cam.project(g)[:2]
    c=material(g)[0]
    rows=[]
    checks=[]
    for phase,x in enumerate(PHASE):
        q=cam.project(h*np.array(x))[0]
        for area in (False,True):
            y,J=reference(cam,q,h,area=area)
            step=.02*h
            if area and m==0:
                truth_low,truth_high=[float(reference(cam,q,h,area=True,t=t)[0]) for t in (-step,step)]
            else:
                truth_low=truth_high=None
            keys=dict(surface=s,camera=a,motion=m,phase=phase,h=h,area=int(area))
            check=(s==1 and a==2 and phase==2)
            if check:
                dt=h*1.e-5
                minus,plus=[cam.project(g,t)[:2] for t in (-dt,dt)]
            for name in METHODS:
                result=measure(name,P,q,h,area,c)
                rows.append(dict(**keys,method=name,target=y,derivative=J,low=truth_low,high=truth_high,
                                 **result))
                if check:
                    b1=measure(name,minus,q,h,area,c)
                    b2=measure(name,plus,q,h,area,c)
                    err=result["failure"] or b1["failure"] or b2["failure"]
                    fd=None if err else (b2["estimate"]-b1["estimate"])/(2*dt)
                    val=result["response"]
                    checks.append(dict(**keys,method=name,failure=err,response=val,fd=fd,
                                       error=None if err else abs(fd-val)))
    return rows,checks


def cases():
    return list(itertools.product(range(3),range(3),range(3),STEPS))


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("output")
    p.add_argument("--workers",type=int,choices=range(1,5),default=1)
    args=p.parse_args()
    if not args.output.isidentifier():
        raise ValueError("identifier")
    folder=RUN/args.output
    folder.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    frozen=sources()
    keys=cases()
    if args.workers==1:
        results=[query(*k) for k in keys]
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.workers) as pool:
            results=pool.starmap(query,keys,chunksize=1)
    data=[x for r,_ in results for x in r]
    fd=[x for _,z in results for x in z]
    if sources()!=frozen or len(data)!=23760 or len(fd)!=330:
        raise ValueError("grid dimensions or stale code")
    outputs={}
    for name,records in (("trials.csv",data),("fd.csv",fd)):
        write_csv(folder/name,records)
        outputs[name]=sha(folder/name)
    report(folder/"receipt.json",dict(sources=frozen,outputs=outputs,n=len(data),checks=len(fd)))
    print("completed",len(data),sum(bool(x["failure"]) for x in data),
          len(fd),perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
