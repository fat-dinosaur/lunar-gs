"""Floating LP proposals and independent componentwise residual checks, R220."""
from pathlib import Path
import json
import time
import sys
import warnings
from itertools import product
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix, hstack

HERE=Path(__file__).resolve().parent
FILE=HERE.parents[2]/"04_月球数据/ratio_geometry/vectors.json"
pair,=[r["views"] for r in json.loads(FILE.read_text()) if r["k"]==0]


def unit(v):
    return np.array(v)/np.linalg.norm(v)


s1,s2=[unit(v["s"]) for v in pair]
v1,v2=[unit(v["v"]) for v in pair]
a1,a2=[v[:2]/v[2] for v in (v1,v2)]
a3=(a1+a2)/2
v3=unit([*a3,1])
e=unit(a1-a2)
D=np.linalg.norm(a1-a2)
t=.489
north=s1[1]+(t-s1[2])*77/63
s3=np.array([-np.sqrt(1-t*t-north*north),north,t])
ss=np.array([s1,s2,s3])
vv=np.array([v1,v2,v3])
aa=np.array([a1,a2,a3])


def ground(u,a):
    z=np.ones_like(u)
    for _ in range(10):
        X=u[...,None]*e+z[...,None]*a
        z=2*np.exp(-np.sum(X*X,axis=-1)/2048)
    return z


def lines(u):
    d=D/2*ground(u,a3)
    return np.stack([u-d,u+d],axis=-1)


def factors(u,west):
    z=ground(u,a3)
    p=-(u[...,None]*e+z[...,None]*a3)*z[...,None]/1024
    i=ss[:,2]-p@ss[:,:2].T
    v=vv[:,2]-p@vv[:,:2].T
    j=1-p@aa.T
    ratio=i[...,2:]/i[...,:2]
    ratio_ls=ratio*(i+v)[...,:2]/(i+v)[...,2:]
    flat=t/ss[:2,2]
    flat_ls=flat*(ss[:2,2]+vv[:2,2])/(t+v3[2])
    low,high=(np.minimum,np.maximum) if west else (np.maximum,np.minimum)
    return j[...,:2]/j[...,2:]*high(flat,flat_ls)/low(ratio,ratio_ls)


def partition(h,west,bounds):
    a,b=bounds
    l,r=int(np.ceil(a/h-1e-9)),int(np.floor(b/h+1e-9))
    if west:
        l,r=-r,-l
    cells=np.arange(l,r)
    # Each map S_j is increasing. Its inverse is the old-view intersection
    # projected to view 3, so all cuts come from old grid boundaries.
    old=np.arange(l-int(1/h)-3,r+int(1/h)+4)*h
    cuts=[np.arange(l,r+1)*h]
    for a,sign in ((a1,1),(a2,-1)):
        z=old+sign*D/2*ground(old,a)
        cuts.append(z[(z>l*h)&(z<r*h)])
    pts=np.sort(np.concatenate(cuts))
    v=(pts[:-1]+pts[1:])/2
    m=np.floor(v/h).astype(int)-l
    dest=np.floor(lines(v)/h).astype(int)-l
    n=len(cells)
    allowed=np.ones((n,2),bool)
    if west:
        # Variables with incoming support outside the window must be zero.
        allowed[:,0]=(cells+1)*h<=lines(np.array(r*h))[0]
        allowed[:,1]=cells*h>=lines(np.array(l*h))[1]
    idx=np.full((n,2),-1,int)
    idx[allowed]=np.arange(allowed.sum())
    dest_idx=idx[dest.clip(0,n-1),[0,1]]
    dest_idx[(dest<0)|(dest>=n)]=-1
    sizes=np.bincount(m,minlength=n)
    assert np.min(np.diff(pts))>1e-10
    assert sizes.max()<=3 and sizes.min()>=1 and allowed.any(axis=1).all()
    return pts,m,dest_idx,idx,sizes


def build(h,west,R,bounds=(20,40)):
    pts,m,dest,idx,sizes=partition(h,west,bounds)
    dx=np.diff(pts)
    n=len(idx)
    p=dx/h
    assert np.max(abs(np.bincount(m,weights=p)-1))<1e-10
    sub=8
    f=factors(pts[:-1,None]+dx[:,None]*np.linspace(0,1,sub+1),west)
    # Smooth branch interpolation envelope. For west take max of both
    # ratio branches, for east min, including a numerical padding term.
    err=(.002/8*(dx/sub)**2+1e-10)[:,None]
    coeff=f.max(axis=1)+err if west else f.min(axis=1)-err
    if R==np.inf:
        row=m
        A=dest
        data=coeff
    else:
        assert sizes.min()==sizes.max()==3
        weights=np.array(list(product([1.,R],repeat=3)))[1:-1]
        q=p.reshape(n,1,3)*weights[None,:,:]
        q/=q.sum(axis=-1,keepdims=True)
        row=np.repeat(np.arange(n),len(weights))
        A=np.repeat(dest.reshape(n,-1),len(weights),axis=0)
        data=(q[...,None]*coeff.reshape(n,1,3,2)).reshape(len(row),-1)
    def sparse(columns,values):
        a,b=np.nonzero(columns>=0)
        return csr_matrix((values[a,b],(a,columns[a,b])),shape=(len(row),idx.max()+1))
    return sparse(A,data),sparse(idx[row],np.ones((len(row),2))),idx,dx.min(),err.max()


def test(A,B,west,gamma,solver="highs-ds"):
    # For positive slack x is the witness. Negative slack yields dual row weights.
    sign=1 if west else -1
    c=np.exp(-sign*gamma)
    M=sign*(A-c*B)
    n,k=M.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        sol=linprog(np.r_[np.zeros(k),-1.],hstack((M,np.ones((n,1)))),np.zeros(n),
                    np.r_[np.ones(k),0.][None,:],[k],bounds=[(0,None)]*k+[(None,None)],
                    method=solver,options=dict(threads=1,primal_feasibility_tolerance=1e-9,
                    dual_feasibility_tolerance=1e-9,time_limit=12.))
    if not sol.success:
        raise ArithmeticError(sol.message)
    x=sol.x[:-1].clip(min=0)
    y=(-sol.ineqlin.marginals).clip(min=0)
    ax,bx=A@x,B@x
    ay,by=A.T@y,B.T@y
    # Check strict row ratios; a zero RHS cannot be ignored in the west.
    good=bx>0
    lower=-np.inf
    if good.any() and (not west or not np.any(ax[~good]>0)):
        lower=np.min(-sign*np.log(np.maximum(ax[good]/bx[good],1e-200)))
    upper=np.inf
    ok=by>0
    if ok.all() and np.all(ay>0):
        upper=np.max(-sign*np.log(np.maximum(ay[ok]/by[ok],1e-200)))
    guess=gamma+sol.x[-1]*np.sum(y)/(c*(bx@y))
    return lower,upper,guess,x,y,sol.x[-1]


def solve(h,west,R):
    A,B,idx,dx,err=build(h,west,R)
    g=.045
    for _ in range(2):
        lo,hi,g,x,y,slack=test(A,B,west,g)
    for guard in (2e-5,1e-4,.0005):
        lo,_,_,x,_,slack=test(A,B,west,g-guard)
        if slack>1e-7 and lo>g-guard:
            break
    assert lo>g-guard and slack>1e-7
    # x is a proposal. Store integral weights, actual proof computed separately.
    w=np.zeros_like(idx,dtype=np.int64)
    w[idx>=0]=np.rint(x[idx[idx>=0]]*1e10).astype(np.int64)
    _,hi,_,_,y,_=test(A,B,west,g+.00002)
    # If some y-columns vanish the ratio is not a valid numerical upper bound.
    if not np.isfinite(hi) or hi>lo+.0002:
        _,hi,_,_,y,_=test(A,B,west,g+.00015)
    return w,dict(lower=float(lo),upper=float(hi) if hi<lo+.005 else None,
                  guess=float(g),min_width=float(dx),pad=float(err))


if __name__=="__main__":
    start=time.perf_counter()
    results={}
    for mm in (200,300,150,120,100,80,50,20):
        for R in (np.inf,6):
            tag=f"{mm}_{R}"
            results[tag]=[]
            for west in (True,False):
                w,info=solve(mm/1000,west,R)
                print(tag,west,info,round(time.perf_counter()-start,2),flush=True)
                results[tag].append(dict(**info,w=w.tolist()))
    path=HERE/"proposal.json"
    if sys.argv[1:]==["--create"]:
        with path.open("x",encoding="ascii",newline="\n") as f:
            f.write(json.dumps(results,allow_nan=False,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        for tag,data in results.items():
            for z,t0 in zip(data,saved[tag],strict=True):
                assert abs(z["guess"]-t0["guess"])<1e-6
