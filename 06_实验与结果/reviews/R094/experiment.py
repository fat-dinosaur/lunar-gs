"""Only independent R094 toy draws. Run once in a single-threaded CPU process."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

import csv
import json
import io
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bounds import Determinant, Z, projected_radius, rays

N=4096
SEED=940025
TAUS=(.5,1.,2.)
ROWS=[]


def geometry(rng):
    n=10
    i,j=np.mgrid[:n,:n].reshape(2,-1)
    B=np.column_stack((np.ones(n*n),i-4.5,j-4.5))
    P=np.eye(len(i))-B@np.linalg.solve(B.T@B,B.T)
    edges=((abs(i[:,None]-i)+abs(j[:,None]-j))==1).astype(float)
    lap=np.diag(edges.sum(axis=0))-edges
    qs=(P/len(i),P@lap@P/(2*edges.sum()))
    eig,basis=np.linalg.eigh(lap)
    def smooth(time):
        return (basis*np.exp(-time*eig))@basis.T
    shift=np.eye(n*n)[10*((i+1)%n)+j]
    filters=(P@smooth(.45)@P,P@(smooth(.8)-np.eye(n*n))@P,P@shift@smooth(.23)@P)
    frame=P@np.column_stack([np.cos(np.pi*a*(i+.5)/n)*np.cos(np.pi*b*(j+.5)/n)
                             for a,b in ((1,1),(2,1),(1,2),(3,2),(2,2),(1,3))])
    U=np.linalg.qr(frame,mode="reduced")[0]
    def low(r):
        return tuple(U[:,2*k:2*k+r]@U[:,2*k:2*k+r].T for k in range(3))
    shape=P@(frame[:,0]+.55*frame[:,1]+.31*frame[:,2]+
             .44*np.exp(-((i-3.4)**2+(j-7.3)**2)/6.))
    shape/=np.sqrt(np.mean(shape**2))
    tilt=B@np.array([3.,.4,-.2])
    L=np.eye(len(i))-lap/16
    thin=np.column_stack([L@rng.normal(size=(len(i),38))/np.sqrt(38),np.zeros(len(i))])
    if max(np.linalg.norm(q@B) for q in qs)>1e-13:
        raise ArithmeticError("plane leakage")
    return P,tilt,shape,qs,(filters,low(1),low(2)),(L,thin)


def matrices(observed,qs,ops,L):
    d=np.stack([observed@h.T for h in ops])
    qd=np.stack([d@q.T for q in qs])
    g=qd@L
    h=np.maximum(0.,np.einsum("mjsn,jsn->mjs",qd,d))
    return d,qd,g,h


def evaluate(grid,amp,tau,rank,method,qd,h,x,b,source,plus,minus,reference):
    # Arrays of linear terms are indexed (metric, direction, scene).
    truth=np.einsum("mjsn,sn->mjs",qd,x-b)
    estimate=np.einsum("mjsn,sn->mjs",qd,source-b)
    error=estimate-truth
    bad=(error>plus+1e-11)|(-error>minus+1e-11)
    miss=np.any(bad,axis=(0,1))
    empty=np.any(plus+minus<0,axis=(0,1))
    chosen,alpha,best=rays(estimate-plus,h)
    alpha[empty]=best[empty]=0
    ix=np.arange(N)
    actual=alpha*(2*truth[:,chosen,ix]-alpha*h[:,chosen,ix])
    realized=actual.min(axis=0)
    width=(plus+minus)/2
    ratio=width/reference
    row=dict(factor=grid,amplitude=amp,tau=tau,dictionary=rank,method=method,n=N,
             misses=int(miss.sum()),empty=int(empty.sum()),negative_upper=int((plus<0).sum()),
             invalid_action=int((realized<best-1e-10).sum()),harm=int((realized<-1e-10).sum()),
             stops=int((alpha==0).sum()),mean_certificate=best.mean(),
             mean_true_min=realized.mean(),mean_true_height=actual[0].mean(),mean_true_gradient=actual[1].mean(),
             mean_radius=width.mean(),median_radius_ratio=np.median(ratio),
             ratio_height=np.median(ratio[0]),ratio_gradient=np.median(ratio[1]),
             mean_upper_slack=(plus-error).mean(),median_upper_slack=np.median(plus-error))
    ROWS.append(row)
    return miss


def corrected(controls,norm2):
    plus=np.empty_like(norm2)
    minus=np.empty_like(norm2)
    for (m,j),d in controls.items():
        plus[m,j],minus[m,j]=d.bounds(norm2[m,j])
    return plus,minus


def algebra(qs,d,qd,x,y,b,noise,plus,minus,miss):
    # Deliberately dense and signed, selected after observing all columns and y.
    b2=b+.32*(y-b)+.04*np.tanh(y)
    weights=np.tanh(np.einsum("jsn,sn->js",d,y-b)/15)
    step=np.einsum("js,jsn->sn",weights,d)
    lower_linear=np.einsum("mjsn,sn->mjs",qd,y-b2)
    penalty=np.maximum(weights,0)*plus+np.maximum(-weights,0)*minus
    err=np.einsum("mjsn,sn->mjs",qd,noise)
    exact_linear=np.einsum("mjsn,sn->mjs",qd,x-b2)
    algebra_error=np.max(abs(lower_linear-exact_linear-err))
    if algebra_error>1e-10:
        raise ArithmeticError("algebra mismatch")
    for m,q in enumerate(qs):
        def energy(r):
            return np.sum((r@q)*r,axis=1)
        actual=energy(b2-x)-energy(b2+step-x)
        lower=2*(weights*lower_linear[m]-penalty[m]).sum(axis=0)-energy(step)
        if np.any((lower>actual+1e-9)&~miss):
            raise ArithmeticError("joint certificate mismatch")
    return algebra_error


def run():
    rng=np.random.default_rng(SEED)
    P,tilt,shape,qs,dicts,factors=geometry(rng)
    keys=("broad","rank1","rank2")
    max_error=0.
    for grid,L in zip(("colored","singular"),factors,strict=True):
        params={(m,j):Determinant(L.T@q@op@L) for m,q in enumerate(qs)
                for j,op in enumerate(dicts[0])}
        for amp in (0,1,4):
            x=amp*shape
            noise=rng.normal(size=(N,L.shape[1]))@L.T
            added=rng.normal(size=(N,L.shape[1]))@L.T
            y=x+tilt+noise
            b=y@(np.eye(len(x))-P)
            for rank,ops in enumerate(dicts):
                d,qd,g,h=matrices(y,qs,ops,L)
                n2=np.einsum("mjsr,mjsr->mjs",g,g)
                naive=Z*np.sqrt(n2)
                if rank:
                    p=projected_radius(rank)*np.sqrt(n2)
                    plus,minus=p,p
                else:
                    plus,minus=corrected(params,n2)
                for tau in TAUS:
                    T,V=y+tau*added,y-added/tau
                    _,qt,gt,ht=matrices(T,qs,ops,L)
                    t2=np.einsum("mjsr,mjsr->mjs",gt,gt)
                    split=Z*math.sqrt(1+tau**-2)*np.sqrt(t2)
                    if np.any(split<=0):
                        raise ArithmeticError("ratio undefined")
                    def obs(method,q,c,source,upper,negative):
                        return evaluate(grid,amp,tau,keys[rank],method,q,c,x,b,source,upper,negative,split)
                    obs("split_T",qt,ht,V,split,split)
                    if rank:
                        pt=projected_radius(rank)*np.sqrt(t2)
                        tail=pt,pt
                    else:
                        tail=corrected(params,t2)
                    obs("full_T",qt,ht,y,*tail)
                    miss=obs("full_y",qd,h,y,plus,minus)
                    if not rank:
                        obs("naive_y",qd,h,y,naive,naive)
                        if tau==TAUS[0]:
                            max_error=max(max_error,algebra(qs,d,qd,x,y,b,noise,plus,minus,miss))
    if len(ROWS)!=180:
        raise ArithmeticError("missing rows")
    return max_error


def checks():
    # Independent dense search checks all vertex/crossing cases of the line optimizer.
    rng=np.random.default_rng(SEED+1)
    c=rng.normal(size=(2,3,128))
    h=np.abs(rng.normal(size=c.shape))
    h[:,:,::11]=0.
    h[0,:,::7]=h[1,:,::7]
    _,_,best=rays(c,h)
    brute=np.zeros(len(best))
    for step in np.linspace(0.,1.,5001):
        brute=np.maximum(brute,np.max(np.min(step*(2*c-step*h),axis=0),axis=0))
    if np.min(best-brute)<-1e-10 or np.max(best-brute)>5e-4:
        raise ArithmeticError("ray search")
    r=Determinant(np.zeros((2,2)))
    a,b=r.bounds(np.array([0.,1.,4.]))
    if not np.array_equal(a,b) or not np.allclose(a,[0,Z,2*Z]):
        raise ArithmeticError("zero derivative")
    return float(np.max(best-brute))


def main():
    e=run()
    gap=checks()
    rows=[r for r in ROWS if r["method"]!="naive_y"]
    focus=next(r for r in rows if (r["factor"],r["amplitude"],r["tau"],r["dictionary"],
               r["method"])==("colored",1,.5,"broad","full_T"))
    k=97
    bound=math.exp((k-Z**2+k*math.log(Z**2/k))/2)
    stats=dict(seed=SEED,n_per_cell=N,rows=len(ROWS),z=Z,rank2=projected_radius(2),
               signed_algebra_max_error=e,ray_grid_max_gap=gap,nominal_miss_range=[
                   min(r["misses"] for r in rows),max(r["misses"] for r in rows)],
               empty_intervals=sum(r["empty"] for r in rows),
               nominal_bad_actions=sum(r["invalid_action"] for r in rows),
               rank97_naive_probability_of_not_failing_upper=bound,
               primary_ratio=float(focus["median_radius_ratio"]))
    print(json.dumps(stats,indent=2))
    f=io.StringIO()
    out=csv.DictWriter(f,fieldnames=ROWS[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(ROWS)
    files={"results.csv":f.getvalue(),"checks.json":json.dumps(stats,indent=2,allow_nan=False)+"\n"}
    for name,text in files.items():
        if sys.argv[1:]==["--check"]:
            if (HERE/name).read_bytes()!=text.encode("ascii"):
                raise ValueError("not byte identical: "+name)
        elif len(sys.argv)==1:
            with (HERE/name).open("xb") as out_file:
                out_file.write(text.encode("ascii"))
        else:
            raise ValueError("expected no options or --check")


if __name__=="__main__":
    main()
