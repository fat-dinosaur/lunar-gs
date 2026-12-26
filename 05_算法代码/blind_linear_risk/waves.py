"""A fixed dictionary of Fourier subspaces. Choose phases only inside simultaneous events."""
from functools import lru_cache
import math
import numpy as np
from guarded_detail.operators import N, SIZE, dual, factor, stress, need

# Both frequencies nonzero: each sine/cosine atom annihilates all affine planes.
K,J=np.meshgrid(np.arange(1,N//2+1),np.r_[np.arange(-N//2+1,0),np.arange(1,N//2+1)],indexing="ij")
K,J=K.ravel(),J.ravel()
DIM=len(K)


def phi(k,j):
    i,l=np.indices(SIZE)
    phase=2*np.pi/N*(k[:,None,None]*i+j[:,None,None]*l)
    return np.stack([np.cos(phase),np.sin(phase)],axis=1)*math.sqrt(2)/N


@lru_cache(None)
def covariances():
    v=np.empty((2,2,DIM,2,2))
    for start in range(0,DIM,32):
        sl=slice(start,start+32)
        a=dual(phi(K[sl],J[sl]))
        for t,L in enumerate((factor,stress)):
            z=L(a).reshape(2,-1,2,N*N)
            v[t,:,sl]=z@z.swapaxes(-2,-1)
    v.flags.writeable=False
    return v


def coefficients(x):
    u=np.fft.fft2(x,norm="ortho")[...,K,J]
    return math.sqrt(2)*np.stack([u.real,-u.imag],axis=-1)


def limits(y,lo,hi,allocated):
    z=coefficients(y)
    v=np.einsum("ji,tmjik,jk->tmj",z,covariances(),z)
    worst=np.maximum((1-lo)*v[0]+lo*v[1],(1-hi)*v[0]+hi*v[1])
    radius=math.sqrt(2*math.log(4*2*DIM/allocated))
    return z,radius*np.sqrt(np.maximum(0,worst))


def pooled(y,b,lo,hi,allocated):
    """Sum only directions with two positive certified slopes. Upper bound paid before screening."""
    z,upper=limits(y,lo,hi,allocated)
    score=np.einsum("jv,mjv->mj",z,coefficients(dual(y-b)))
    use=np.flatnonzero(np.min(score-upper,axis=0)>1.e-10)
    if not len(use):
        return np.zeros(SIZE),np.zeros(2),[]
    direction=np.einsum("kv,kvij->ij",z[use],phi(K[use],J[use]))
    need(np.isfinite(direction).all(),"invalid Fourier synthesis")
    return direction,upper[:,use].sum(axis=1),use.tolist()
