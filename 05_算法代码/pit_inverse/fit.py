"""Profile a common unknown reflectance field for each proposed depth, using A only."""
from time import perf_counter
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import diags, vstack, eye, kron
from scipy.sparse.linalg import splu
from pit_forward import profile
from .optics import check, Frame, Design, MODELS, SIDE

DEPTH = np.linspace(-1.,3.,33)
ALL = ("zero","corr")+MODELS
LAMBDA = .001
D1 = diags([-np.ones(SIDE-1),np.ones(SIDE-1)],[0,1],shape=(SIDE-1,SIDE))
GRAD = vstack([kron(eye(SIDE),D1),kron(D1,eye(SIDE))]).tocsr()
K = (GRAD.T @ GRAD).tocsc()
CX, CY = (a.flatten() for a in np.meshgrid(np.linspace(-10.,10.,41),np.linspace(-10.,10.,41)))


def design(frames, pair, d, simple=False):
    return tuple(Design(f,d,pair.shape,ray_only=simple) for f in frames)


def maps(ops, pair, model, law):
    return vstack([o.matrix(v,model,law) for o,v in zip(ops,pair.views,strict=True)]).tocsr()


def pixels(frames, pair):
    return np.concatenate([v.image[f.row,f.col] for f,v in zip(frames,pair.views,strict=True)])


def solve(A, y, reg=LAMBDA):
    """Distinct RHS only share a matrix factorisation. Fit without a mass penalty."""
    check(np.isfinite(reg) and reg>0., "regularizer")
    check(y.ndim==2 and len(y)==A.shape[0] and np.isfinite(y).all(), "pixel data")
    check(A.shape[1]==K.shape[0] and np.isfinite(A.data).all(), "design")
    M = (A.T@A+reg*K).tocsc()
    rhs = A.T@y
    factor = splu(M,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
                  options={"SymmetricMode":True})
    x = factor.solve(rhs)
    err = np.max(abs(M@x-rhs),axis=0)/np.maximum(np.max(abs(rhs),axis=0),1.)
    check(np.max(err)<2.e-10 and np.isfinite(x).all(), "linear residual")
    pred = A@x
    sse = np.sum((y-pred)**2,axis=0)
    loss = sse+reg*np.sum((GRAD@x)**2,axis=0)
    out = np.mean((x<0.)|(x>1.),axis=0)
    return dict(loss=loss,sse=sse,coef=x,out=out,normal=err)


def zncc(batch,depth):
    """Profile a spatially constant gain/offset by zero-mean normalized correlation."""
    x=profile(CX,CY,depth,batch[0].shape)[0]
    tmp=[]
    for k,v in enumerate(batch[0].views):
        u,r,ok=v.local(CX,CY,x)
        check(ok.all() and min(u.min(),r.min())>=3 and max(u.max(),r.max())<=92,"corr support")
        val=np.column_stack([map_coordinates(pair.views[k].image,[r,u],order=3)
                             for pair in batch])
        val-=val.mean(axis=0)
        den=np.linalg.norm(val,axis=0)
        check((den>1.e-12).all(),"constant image")
        tmp.append(val/den)
    return .5*np.sum((tmp[0]-tmp[1])**2,axis=0)


def minimize(grid, losses):
    """One deterministic equispaced local quadratic refinement, lower index on ties."""
    check(len(grid)>=3 and (np.diff(grid)>0).all() and
          np.ptp(np.diff(grid))<1.e-13 and np.isfinite(losses).all() and
          losses.ndim==2 and losses.shape[0]==len(grid),"profile")
    k = np.argmin(losses,axis=0)
    col=np.arange(len(k))
    ok = (k>0)&(k<len(grid)-1)
    step=grid[1]-grid[0]
    i=np.clip(k,1,len(grid)-2)
    u,v,w=(losses[i+j,col] for j in [-1,0,1])
    curv=u+w-2*v
    shift=np.divide(.5*(u-w),curv,out=np.zeros_like(curv),where=ok&(curv>0))
    return grid[k]+step*np.clip(shift,-.5,.5),k,~ok


def same_geometry(p,q):
    return p.shape==q.shape and all(
        (v.pid,v.sample0,v.line0,v.rotation_deg)==(w.pid,w.sample0,w.line0,w.rotation_deg)
        for v,w in zip(p.views,q.views,strict=True))


def fitted(batch, settings, *, models=MODELS, grid=DEPTH):
    """Batch is a list of A pairs. settings = [(assumed law, regularizer), ...].

    The different designs share geometry. Every image column has a separate objective.
    """
    start=perf_counter()
    check(batch and settings and all(len(q.views)==2 and q.epoch=="A" and
          same_geometry(q,batch[0]) for q in batch), "only A, one shape and camera pair")
    check(len(set(models))==len(models) and all(m in MODELS for m in models),"model set")
    frames=tuple(Frame(v) for v in batch[0].views)
    y=np.column_stack([pixels(frames,p) for p in batch])
    # Group only identical illumination/view geometries, never by appearance or ground truth.
    subgroups={}
    for i,p in enumerate(batch):
        key=tuple((tuple(v.sun),tuple(v.view)) for v in p.views)
        subgroups.setdefault(key,[]).append(i)
    dims=len(grid),len(batch)
    fields=("loss","sse","out","normal")
    values={(m,law,r):{k:np.full(dims,np.nan) for k in fields}
            for law,r in settings for m in models}
    corr=np.empty(dims)
    times={m:0. for m in ("build","corr",*models)}
    for j,d in enumerate(grid):
        t=perf_counter()
        ops=design(frames,batch[0],d)
        times["build"]+=perf_counter()-t
        t=perf_counter()
        corr[j]=zncc(batch,d)
        times["corr"]+=perf_counter()-t
        for ids in subgroups.values():
            for m in models:
                t=perf_counter()
                for law in dict.fromkeys(x[0] for x in settings):
                    A=maps(ops,batch[ids[0]],m,law)
                    for l,r in settings:
                        if l!=law:
                            continue
                        result=solve(A,y[:,ids],r)
                        for k in fields:
                            values[m,l,r][k][j,ids]=result[k]
                times[m]+=perf_counter()-t
    times["elapsed"]=perf_counter()-start
    times["normal"]=max(np.max(v["normal"]) for v in values.values())
    values["corr",None,None]={"loss":corr}
    out={}
    for key,arr in values.items():
        val,k,edge=minimize(grid,arr["loss"])
        table={name:x[k,np.arange(k.size)] for name,x in arr.items()}
        out[key]=dict(depth=val,index=k,edge=edge,**table)
    return out,values,times
