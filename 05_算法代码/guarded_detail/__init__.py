"""One-step data reuse with two simultaneous improvement bounds."""
from functools import lru_cache
from math import erfc, sqrt, exp
from .segments import window, LEVEL
import numpy as np
from .operators import base, check, dual, factor, need, other, remove, smooth, stress, wiener

SCALES=(.85,1.35,2.15,3.8,7.5)
M=len(SCALES)
QUANTILE=3.5
GUARDS=("single","paired","guard","tent","calibrated","control")
NODES=16
CUT=1.e-8
K=2*M
need(4*2*2*K*.5*erfc(QUANTILE/sqrt(2.))+8*exp(-LEVEL)<.05,"group bound")


def directions(t,b):
    return np.stack([smooth(t,u,kind)-b for kind in ("gauss","tent") for u in SCALES])


def pointwise(q,y):
    return np.sum(q*y,axis=(-2,-1))


def split(y,z,b):
    # Direction axis j, validation sign s, loss m. Neither 'b' nor z is used to form d.
    w=factor(z)
    delta=other(z)
    t=np.stack((y+w,y-w))
    d=np.stack([directions(v,base(v)) for v in t])
    q=dual(d)
    q0=factor(q)
    q1=stress(q)
    a1=other(q)
    n0=pointwise(q0,q0)
    n1=pointwise(q1,q1)
    extra=a1-q0
    slope=n1-n0+2*pointwise(q0,extra)
    curv=pointwise(extra,extra)
    score0=pointwise(q,np.stack((y-w-b,y+w-b))[:,None])
    tilt=pointwise(q,np.stack((w-delta,delta-w))[:,None])
    half=score0-QUANTILE*np.sqrt(2*n0)
    # One common theta for the two signs. Tangent majorizes sqrt on each cell.
    def envelope(a,bound):
        worst=np.full((2,K),np.inf)
        for i in range(NODES):
            lo=a+(bound-a)*i/NODES
            hi=a+(bound-a)*(i+1)/NODES
            t=(lo+hi)/2
            mid=np.maximum(2*n0+t*(slope+t*curv),1.e-30)
            for u in (lo,hi):
                v=2*n0+u*(slope+u*curv)
                penalty=QUANTILE*(mid+v)/(2*np.sqrt(mid))
                worst=np.minimum(worst,(score0+u*tilt-penalty).mean(axis=1))
        return worst
    worst=envelope(0.,1.)
    restricted=np.maximum(worst,envelope(*window(y)))
    nominal=half.mean(axis=1)
    need(np.all(worst<=nominal+1.e-12),"envelope must include theta zero")
    return d,half[:,0],score0.mean(axis=1),nominal,worst,restricted


@lru_cache(None)
def bank(n):
    """Search all vertices and all two-direction mixtures on the eighth grid."""
    e=np.eye(n)
    mesh=list(e)
    mesh.extend((a*e[i]+(8-a)*e[j])/8 for i in range(n) for j in range(i) for a in range(1,8))
    return np.array(mesh)


def choose(d,score):
    """Maximize the smaller improvement along rays with nonnegative step at most one."""
    n=len(d)
    mix=bank(n)
    gram=dual(d).reshape(2,n,-1) @ d.reshape(n,-1).T
    slopes=score@mix.T
    gain=np.maximum(0.,np.sum((mix@gram)*mix,axis=2))
    # The max of a lower envelope is at a boundary, a crossing, or a vertex.
    div=gain[0]-gain[1]
    x=np.divide(2*(slopes[0]-slopes[1]),div,out=np.zeros_like(div),where=abs(div)>1.e-20)
    steps=np.clip(np.vstack((np.ones(len(mix)),x,slopes/np.maximum(gain,1.e-30))),0.,1.)
    values=steps[None,:,:]*(2*slopes[:,None,:]-steps[None,:,:]*gain[:,None,:])
    least=values.min(axis=0)
    k,j=np.unravel_index(least.argmax(),least.shape)
    weights=steps[k,j]*mix[j] if least[k,j]>=CUT else np.zeros(n)
    step=weights @ d.reshape(n,-1)
    lb=2*(score@weights)-((gram@weights)*weights).sum(axis=-1)
    need(np.min(weights)>=0 and weights.sum()<=1+1e-12 and (
        (not weights.any()) or lb.min()>.99*CUT),"invalid choice")
    return step.reshape(d.shape[1:]),dict(weights=weights.tolist(),lb=lb.tolist())


def predict(y,zeta):
    check(y)
    check(zeta)
    b=base(y)
    d,single,open_,pair,safe,narrow=split(y,zeta,b)
    pair_d=d.mean(axis=0)
    full=directions(y,b)[:M]
    yscore=pointwise(dual(full),y-b)
    outputs={"raw":y.copy(),"plane":b,"global":y-remove(y),
             "gs_fine":b+full[1],"gs_coarse":b+full[3],"wiener":wiener(y)}
    notes={}
    for method,dic,slopes in [
        ("reuse",full,yscore),
        ("untaxed",pair_d[:M],open_[:,:M]),
        ("single",d[0,:M],single[:,:M]),
        ("paired",pair_d[:M],pair[:,:M]),
        ("guard",pair_d[:M],safe[:,:M]),
        ("tent",pair_d[M:],safe[:,M:]),
        ("calibrated",pair_d[:M],narrow[:,:M]),
        ("control",pair_d[M:],narrow[:,M:])]:
        step,notes[method]=choose(dic,slopes)
        outputs[method]=b+step
    for out in outputs.values():
        check(out)
    return outputs,notes
