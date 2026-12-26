"""Noncentral Gaussian energy lower bound, no random split or post-selection of s."""
import math
from functools import lru_cache
import numpy as np
from scipy.fft import dct
from scipy.linalg import eigh
from guarded_detail.operators import N,PIXELS,remove,factor,stress,E,S
from guarded_detail.segments import BASE,RATIO
from .local_metric import C,U,gram,inner


def diagonal():
    f=np.fft.fft(np.eye(N),norm="ortho")
    a,b=[np.sum(f.conj()*(k@f),axis=0).real for k in (C,U)]
    w=(1.-np.outer(a+b,a)-np.outer(a,b))/PIXELS
    return np.maximum(0.,w)


SIG0=BASE**2
DIFF=SIG0*(RATIO-1.)
DIAG=diagonal()
COST=.01
LEVEL=300.


def lower(y,lo,hi):
    """Tangent Hadamard envelope. Any r gives a valid variational lower bound."""
    z=remove(y)
    s=LEVEL
    high=SIG0+hi*DIFF
    den=1.+2*s*DIAG*high
    # r approximates (I+2s Sigma_hi W)^-1 z. Accuracy affects power only.
    def pre(u):
        return np.fft.ifft2(np.fft.fft2(u)/den).real
    r=pre(z)
    for _ in range(3):
        wr=gram(r)
        lhs=r+2*s*np.fft.ifft2(high*np.fft.fft2(wr)).real
        r=r+pre(z-lhs)
    wr=gram(r)
    v=abs(np.fft.fft2(wr,norm="ortho"))**2
    ld=np.log1p(2*s*DIAG*high).sum()
    val=(inner(wr,2*z-r)-2*s*np.sum(v*high)
         -(.5*ld+math.log(4./COST))/s)
    deriv=-2*s*np.sum(v*DIFF)-np.sum(DIAG*DIFF/den)
    return float(min(val,val+(lo-hi)*deriv)-1.e-10)


METER=.0001
CORRECTION=math.log(COST/(COST-METER))/LEVEL


def upper_rms(y,lo,hi):
    """Reserve METER from COST for an observable upper bound on the truth RMS."""
    u=remove(y)
    norm=math.sqrt(max(0.,float(inner(u,gram(u)))))
    spectrum=np.maximum(SIG0+lo*DIFF,SIG0+hi*DIFF)
    # W <= I / PIXELS; trace dominates the squared Frobenius norm divided by op.
    op=spectrum.max()/PIXELS
    trace=(spectrum*DIAG).sum()
    x=math.log(4./METER)
    return float(norm+math.sqrt(trace+2*math.sqrt(x*op*trace)+2*x*op)+1.e-10)


# Further projection onto preassigned subspaces of the stacked detail residuals.
PROJECTED=.003
SUBS=("ring","core","across","narrow","high")


def atoms(kind):
    if kind in ("ring","across","narrow","high"):
        i,j=np.indices((N,N))
        ok=(np.hypot(i,j)>=14)&(np.hypot(i,j)<33)
        if kind=="across":
            ok=(j>=18)&(np.hypot(i,j)<38)
        if kind=="narrow":
            ok=(np.hypot(i,j)>=23)&(np.hypot(i,j)<31)
        if kind=="high":
            ok=(j>=24)&(np.hypot(i,j)<44)
        f=dct(np.eye(N),type=2,axis=0,norm="ortho")
        return f[i[ok],:,None]*f[j[ok],None,:]
    if kind=="core":
        i,j=np.where(np.hypot(E,S)<20.)
        d=np.zeros((len(i),N,N))
        d[np.arange(len(i)),i,j]=1.
        return d
    raise ValueError("unknown energy subspace")


@lru_cache(None)
def projected_model(kind):
    s=500. if kind in ("ring","core") else 900.
    raw=atoms(kind)
    n=len(raw)
    w=gram(raw).reshape(n,-1)
    g=w@raw.reshape(n,-1).T
    # Do not need an explicitly orthonormal H basis. Work in the Gram metric.
    def covariance(L):
        a=L(w.reshape(n,N,N)).reshape(n,-1)
        return a@a.T
    g=(g+g.T)/2
    d0=g+2*s*covariance(factor)
    d1=g+2*s*covariance(stress)
    eig,vec=eigh(d1,d0)
    if np.min(eig)<=0:
        raise ArithmeticError("subspace covariance")
    ld0=2.*(np.log(np.diag(np.linalg.cholesky(d0))).sum()
            -np.log(np.diag(np.linalg.cholesky(g))).sum())
    t=vec.T@w
    for a in (t,eig):
        a.flags.writeable=False
    return s,t,eig,ld0


def projected(y,lo,hi,kind):
    s,t,eig,ld=projected_model(kind)
    z=(t@remove(y).ravel())**2
    delta=eig-1.
    # Every tangent is a global minorant. Even inexact location of the minimum is safe.
    left,right=lo,hi
    result=-math.inf
    for _ in range(15):
        mid=(left+right)*.5
        a=1.+mid*delta
        value=(z/a).sum()-(ld+np.log(a).sum()+2*math.log(4./PROJECTED))/(2*s)
        derivative=-np.sum((z/a+.5/s)*delta/a)
        result=max(result,value+min((lo-mid)*derivative,(hi-mid)*derivative))
        if hi==lo:
            break
        if derivative>0:
            right=mid
        else:
            left=mid
    return float(result-1.e-10)
