"""E029 development A. Keep the disclosure fields outside the depth solver."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent),str(ROOT/"04_月球数据")]

from pit_forward import simulate_a
from pit_inverse.fit import fitted, ALL, LAMBDA, DEPTH
import numpy as np

LAWS=("lambert","ls")
WORLD=("P","M","F")
READ=(0.,.002)
OUT=ROOT/"local/rehearsal/E029"


def digest(a):
    return sha256(np.ascontiguousarray(a,dtype="<f8").tobytes()).hexdigest()


def trials(group):
    # Do not expose id, world, label or any unobserved image to the inverse solver.
    scan = list(product(LAWS,(False,True),READ,WORLD,(2,3) if group<4 else (2,)))
    batch = [simulate_a(group,w,law=l,rotate=r,noise=s,sub=sub) for l,r,s,w,sub in scan]
    settings = list(product(LAWS,(LAMBDA,.0001,.01) if group<4 else (LAMBDA,)))
    output,profiles,timing = fitted(batch,settings)
    rows=[]
    for i,(l,r,s,w,sub) in enumerate(scan):
        image_sha=digest(batch[i].images)
        cases={"base":(l,LAMBDA)}
        if group<4 and sub==2:
            cases.update(low=(l,.0001),high=(l,.01),wrong=(LAWS[1-LAWS.index(l)],LAMBDA))
        elif sub==3:
            cases={"sub3":(l,LAMBDA)}
        for variant,(assumed,reg) in cases.items():
            for model in ALL:
                obj=dict(group=group,law=l,rotate=int(r),noise=s,world=w,variant=variant,
                         sub=sub,image_sha=image_sha,method=model,assumed=assumed,reg=reg)
                if model=="zero":
                    row=dict(depth=0.,index="",edge=0,loss="",sse="",out="",normal="",curve_sha="")
                else:
                    key=(model,None,None) if model=="corr" else (model,assumed,reg)
                    vals=output[key]
                    row={k:float(arr[i]) for k,arr in vals.items()}
                    row["index"]=int(row["index"])
                    row["edge"]=int(row["edge"])
                    row["curve_sha"]=digest(profiles[key]["loss"][:,i])
                rows.append(dict(**obj,**row))
    return rows,timing


def job(item):
    folder,g=item
    rows,t=trials(g)
    path=folder/f"a{g:02}.csv"
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (folder/f"a{g:02}.time.json").write_text(json.dumps(t,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return g,len(rows),sha256(path.read_bytes()).hexdigest(),round(t["elapsed"],2)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    arg=argparse.ArgumentParser()
    arg.add_argument("--workers",type=int,choices=range(1,5),default=1)
    arg.add_argument("--folder",required=True)
    arg.add_argument("--groups",nargs="+",type=int,choices=range(8),default=list(range(8)))
    options=arg.parse_args()
    if not options.folder.isalnum() or len(set(options.groups))!=len(options.groups):
        raise ValueError("output name or repeated group")
    dest=OUT/options.folder
    dest.mkdir(parents=True,exist_ok=True)
    if any((dest/f"a{g:02}.{suffix}").exists() for g in options.groups for suffix in ("csv","time.json")):
        raise FileExistsError("never replace a completed group")
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        jobs=[pool.submit(job,(dest,g)) for g in options.groups]
        for f in as_completed(jobs):
            print(*f.result(),flush=True)
