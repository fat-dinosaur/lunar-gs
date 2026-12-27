"""E029. Refit a common albedo field on A, then apply frozen proposals to B."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[1]/"04_月球数据")]
import numpy as np
from scipy.ndimage import map_coordinates
from pit_forward import simulate_a, simulate_b, profile
from pit_inverse.collect import read_a, need, as_csv, METHODS, OUT
from pit_inverse.fit import solve, maps, design, pixels, Frame, LAMBDA, DEPTH, minimize, CX, CY
from pit_inverse.run import digest

EXTRA=("negative","shift")
REGIONS=("whole","inner","annulus")
ID=("law","rotate","noise","world")


def cropped(batch):
    """Check sensitivity of corr to its spline prefilter, using only the centre crop."""
    loss=[]
    for d in DEPTH:
        z=profile(CX,CY,d,batch[0].shape)[0]
        tmp=[]
        for k,v in enumerate(batch[0].views):
            u,r,ok=v.local(CX,CY,z)
            if not (ok.all() and min(u.min(),r.min())>=28. and max(u.max(),r.max())<=67.):
                return [None]*len(batch)
            val=np.column_stack([map_coordinates(p.views[k].image[28:68,28:68],
                [r-28,u-28],order=3) for p in batch])
            val-=val.mean(axis=0)
            scale=np.linalg.norm(val,axis=0)
            tmp.append(np.divide(val,scale,where=scale>1.e-12,out=np.full_like(val,np.nan)))
        loss.append(.5*np.sum((tmp[0]-tmp[1])**2,axis=0))
    loss=np.array(loss)
    finite=np.isfinite(loss).all(axis=0)
    results=np.full(len(batch),np.nan)
    if finite.any():
        results[finite]=minimize(DEPTH,loss[:,finite])[0]
    return [float(a) if np.isfinite(a) else None for a in results]


def settings(a, method, rows):
    name=method if method in METHODS else "transport"
    d=float(rows[name]["depth"])
    if method=="negative":
        d=-d
    if method=="shift":
        return replace(a,shape=replace(a.shape,cx=a.shape.cx+a.shape.w)),d
    return a,d


def refit(frames, a, depth):
    need(a.epoch=="A","refit cannot access B")
    A=maps(design(frames,a,depth,simple=True),a,"height",a.law)
    y=pixels(frames,a)[:,None]
    fit=solve(A,y,LAMBDA)
    coef=fit["coef"][:,0]
    active=np.asarray(A.sum(axis=0)).ravel()>0.
    outside=(coef<0.)|(coef>1.)
    return coef,active,dict(a_sse=fit["sse"][0],a_objective=fit["loss"][0],
            a_active=int(active.sum()),a_out=int(sum(outside&active)),a_normal=fit["normal"][0],
            albedo_sha=digest(coef))


def masks(frames):
    dist=np.concatenate([(f.col-48)**2+(f.row-48)**2 for f in frames])
    regions=(dist<=144,dist<=36,(dist>36)&(dist<=144))
    need([int(m.sum()) for m in regions]==[882,226,656],"support")
    return regions


def score(frames, b, shape, depth, coef, active):
    need(b.epoch=="B","B only")
    proposal=replace(b,shape=shape)
    B=maps(design(frames,proposal,depth,simple=True),proposal,"height",proposal.law)
    y=pixels(frames,b)
    pred=B@coef
    vals=(y-pred)**2
    whole,inner,annulus=masks(frames)
    unseen=B@(~active).astype(float)/B.sum(axis=1).A1
    need(np.isfinite(vals).all() and np.isfinite(unseen).all(),"invalid holdout prediction")
    return dict(mse=float(vals[whole].mean()),inside=float(vals[inner].mean()),
                outside=float(vals[annulus].mean()),unsupported=int(np.sum(unseen[whole]>0)),
                max_share=float(np.max(unseen[whole])),b_pred_sha=digest(pred[whole]))


def block(g):
    rows=defaultdict(dict)
    for r in read_a():
        if int(r["group"])==g and r["variant"]=="base":
            rows[tuple(r[x] for x in ID)][r["method"]]=r
    need(len(rows)==24,"cases")
    return rows


def simulate(g, ident, epoch, rotate=None):
    law,turn,s,w=ident
    if epoch=="A":
        return simulate_a(g,w,law=law,rotate=bool(int(turn)),noise=float(s))
    need(epoch=="B" and type(rotate)==bool,"wrong phase")
    return simulate_b(g,w,law=law,rotate=rotate,noise=float(s))


def stage_a(g, rows):
    inputs={k:simulate(g,k,"A") for k in rows}
    corr=cropped(list(inputs.values()))
    corrected=dict(zip(inputs,corr,strict=True))
    frames=tuple(Frame(v) for v in next(iter(inputs.values())).views)
    frozen={}
    for ident,pair in inputs.items():
        records=rows[ident]
        need({r["image_sha"] for r in records.values()}=={digest(pair.images)},"A identity")
        for model in METHODS+EXTRA:
            a,d=settings(pair,model,records)
            x,active,meta=refit(frames,a,d)
            x.flags.writeable=active.flags.writeable=False
            note=dict(group=g,**dict(zip(ID,ident,strict=True)),method=model,depth=d,
                      corr_crop=corrected[ident] if model=="corr" else "",**meta)
            frozen[ident,model]=(a.shape,x,active,note)
    return frozen


def job(dest,g):
    start=perf_counter()
    rows=block(g)
    predictions=stage_a(g,rows)
    t=perf_counter()
    out=[]
    for rot in (False,True):
        data={k:simulate(g,k,"B",rot) for k in rows}
        frames=tuple(Frame(v,True) for v in next(iter(data.values())).views)
        for (ident,model),(shape,x,active,meta) in predictions.items():
            b=data[ident]
            res=score(frames,b,shape,meta["depth"],x,active)
            out.append(dict(**meta,b_turn=int(rot),b_img_sha=digest(b.images),**res))
    need(len(out)==480,"output count")
    raw=as_csv(out)
    with (dest/f"b{g:02}.csv").open("xb") as f:
        f.write(raw)
    return g,sha256(raw).hexdigest(),round(t-start,2),round(perf_counter()-t,2)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--folder",required=True)
    arg.add_argument("--workers",type=int,choices=range(1,5),default=1)
    arg.add_argument("--groups",nargs="+",type=int,choices=range(8),default=list(range(8)))
    opt=arg.parse_args()
    need(opt.folder.isalnum() and len(set(opt.groups))==len(opt.groups),"output")
    target=OUT/opt.folder
    target.mkdir(parents=True,exist_ok=True)
    need(not any((target/f"b{g:02}.csv").exists() for g in opt.groups),"existing B file")
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        tasks=[pool.submit(job,target,g) for g in opt.groups]
        for task in as_completed(tasks):
            print(*task.result(),flush=True)
