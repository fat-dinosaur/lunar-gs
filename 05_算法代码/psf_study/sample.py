"""Three normalized screen splats using projection and lattice differences alone."""
from math import sqrt,pi,erf,exp
import numpy as np
from scipy.special import ndtr
from moment import Kernel

STD=.75
CUT=8.
RETAIN=erf(CUT/sqrt(2.))
HALF=.45
V0=STD**2*(1-2*CUT*exp(-.5*CUT**2)/sqrt(2*pi)/RETAIN)
SAMPLE=("sample","surface","moment_gauss")


def sensor(z,area,replace):
    """1-D kernel and derivative with respect to the normalized sample position."""
    if replace and area:
        v=V0+HALF**2/3
        v0=np.exp(-.5*z*z/v)
        return v0,-z*v0/v
    if not area:
        v0=np.where(abs(z)<STD*CUT,np.exp(-.5*(z/STD)**2),0.)
        return v0,-z*v0/STD**2
    low=(abs(z)-HALF)/STD
    high=(abs(z)+HALF)/STD
    # Reflect CDF arguments so that the right tail is evaluated stably.
    def phi(x):
        return np.where(x<CUT,np.exp(-.5*x*x)/sqrt(2*pi),0.)
    w=(ndtr(-np.minimum(low,CUT))-ndtr(-np.minimum(high,CUT)))/(2*HALF*RETAIN)
    dw=np.sign(z)*(phi(high)-phi(low))/(STD*2*HALF*RETAIN)
    return w,dw


def det(u,v):
    return u[...,0]*v[...,1]-v[...,0]*u[...,1]


def fit(P,dP,q,h,*,area,method):
    if method not in SAMPLE:
        raise ValueError("unknown quadrature")
    z,dz=(P-q)/h,dP/h
    x,b=sensor(z,area,method=="moment_gauss")
    w=x[...,0]*x[...,1]
    d=b*dz
    dw=d[...,0]*x[...,1]+d[...,1]*x[...,0]
    if (not area or method!="moment_gauss") and (np.any(w[[0,-1],:]) or np.any(w[:,[0,-1]])):
        raise ValueError("outer ring")
    w,dw=w[1:-1,1:-1],dw[1:-1,1:-1]
    if method!="sample":
        def grad(z):
            return .5*(z[1:-1,2:]-z[1:-1,:-2]),.5*(z[2:,1:-1]-z[:-2,1:-1])
        u,v=grad(z)
        du,dv=grad(dz)
        D=det(u,v)
        if np.any((w>0)&(D<=0)):
            raise ValueError("orientation")
        dD=det(du,v)+det(u,dv)
        w,dw=w*abs(D),dw*abs(D)+w*np.sign(D)*dD
    j,i=np.nonzero((w!=0)|(dw!=0))
    w,dw=w[j,i],dw[j,i]
    scale=w.sum()
    if not scale>0:
        raise ValueError("no samples")
    w=w/scale
    dw=(dw-w*dw.sum())/scale
    return Kernel((j+1,i+1),w,dw,0.,1.,0)
