"""Joint three-functional calibration of fixed linear maps on a single elevation grid."""
import math
from functools import lru_cache
import numpy as np

from guarded_detail.operators import SIZE,check,base,dual,factor,stress,need
from guarded_detail.segments import window
from blind_linear_risk import waves,engine
from . import energy
from .screen import interval
from .spatial import LOCAL,LOW,EDGE,material,build
from .local_metric import gram,inner

FIRST=("detail","boost","east_boost")
SECOND=FIRST+LOCAL
THIRD=FIRST+LOW+EDGE+("col",)
ACTIVE=FIRST+("x6",)
PHASE=.008
COST_PAD=1.e-10


def triple(z):
    return np.concatenate((dual(z),gram(z)[None]),axis=0)


@lru_cache(None)
def summary(name):
    w,sign,eig,fro=material(name)
    p=len(w)
    ev=np.zeros((2,3,p))
    norms=np.zeros((2,3))
    ev[:,:2]=eig
    norms[:,:2]=fro
    for e,L in enumerate((factor,stress)):
        a,r=np.empty_like(w),np.empty_like(w)
        for start in range(0,p,32):
            sl=slice(start,start+32)
            z=w[sl].reshape(-1,*SIZE)
            a[sl]=L(z).reshape(len(z),-1)
            r[sl]=L(gram(z)).reshape(len(z),-1)*sign[sl,None]
        M=a@r.T
        ev[e,2]=np.linalg.eigvalsh((M+M.T)/2)
        norms[e,2]=np.sum((a@a.T)*(r@r.T))
    for array in (ev,norms):
        array.flags.writeable=False
    return ev,norms


@lru_cache(None)
def phase_cov():
    v=np.empty((2,3,waves.DIM,2,2))
    v[:,:2]=waves.covariances()
    for i in range(0,waves.DIM,32):
        s=slice(i,i+32)
        q=gram(waves.phi(waves.K[s],waves.J[s]))
        for e,L in enumerate((factor,stress)):
            z=L(q).reshape(len(q),2,-1)
            v[e,2,s]=z@z.swapaxes(-2,-1)
    v.flags.writeable=False
    return v


def phases(y,b,lo,hi):
    z=waves.coefficients(y)
    coeff=waves.coefficients(triple(y-b))
    coeff[2]=waves.coefficients(gram(y))
    score=np.einsum("jv,mjv->mj",z,coeff)
    v=np.einsum("ji,tmjik,jk->tmj",z,phase_cov(),z)
    var=np.maximum(engine.line(v,lo),engine.line(v,hi))
    limit=np.sqrt(2*math.log(4*3*waves.DIM/PHASE)*np.maximum(var,0.))
    keep=np.flatnonzero((score-limit>COST_PAD).all(axis=0))
    if not len(keep):
        return np.zeros(SIZE),np.zeros(3),[]
    d=np.einsum("kv,kvij->ij",z[keep],waves.phi(waves.K[keep],waves.J[keep]))/len(keep)
    return d,limit[:,keep].mean(axis=1),keep.tolist()


def calibrated(y,noise,names):
    check(y)
    need(noise in ("nominal","stress","calibrated","segment"),"noise model")
    active=names==ACTIVE
    restrict=interval if active else window
    lo,hi=restrict(y) if noise=="calibrated" else {
        "nominal":(0.,0.),"stress":(1.,1.),"segment":(0.,1.)}[noise]
    budget=energy.COST if active else 0.
    cost=math.log(4*3*len(names)/(.05-(.01 if noise=="calibrated" else 0.)-PHASE-budget))
    b=base(y)
    d=build(y,names)
    q=triple(d)
    v=np.stack([(L(q)**2).sum(axis=(-1,-2)) for L in (factor,stress)])
    e,n=zip(*(summary(name) for name in names),strict=True)
    beta,p=engine.schedule(names,e,np.stack(n,axis=-1),cost)
    if names==THIRD or active:
        for j,name in enumerate(names):
            if name in EDGE or name=="col":
                beta[:,:,j]*=2.
                temp=beta[:,:,j]
                p[:,:,j]=temp*(cost-np.log1p(-e[j]/temp[:,:,None]).sum(axis=-1))
    upper=engine.envelope(beta,p,v,lo,hi)
    extra,u,keep=phases(y,b,lo,hi)
    d=np.concatenate((d,extra[None]))
    upper=np.column_stack((upper,u))
    score=inner(triple(d),y)
    score[:2]-=inner(dual(d),b)
    slopes=score-upper-COST_PAD
    need(np.isfinite(slopes).all(),"nonfinite lower bounds")
    en=energy.lower(y,lo,hi) if active else 0.
    need(np.isfinite(en),"nonfinite energy")
    return b,d,slopes,dict(energy_raw=en,noise=noise,interval=[lo,hi],names=[*names,"waves"],waves=keep,
                          slopes=slopes.tolist(),upper=upper.tolist(),cost=cost)
