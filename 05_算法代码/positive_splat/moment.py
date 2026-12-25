"""Positive projected test functions on an indexed material lattice, with a JVP.

Only the shape of the projected grid, q, spacing and a matched projection
variation are consumed. No material derivatives, ray coordinates or Jacobians.
"""
from dataclasses import dataclass
import numpy as np

VAR = .75**2
RADIUS = 6.
TOL = 1.e-12
MODES = ("prior","affine","quadratic","short","signed","positive")


class Rejected(ValueError):
    """A numerical or input failure does not certify infeasibility."""


def need(ok, message):
    if not ok:
        raise Rejected(message)


@dataclass
class Kernel:
    index: tuple
    w: np.ndarray
    dw: np.ndarray
    residual: float
    condition: float
    steps: int

    def apply(self, material):
        c = material[self.index]
        return float(self.w@c), float(self.dw@c)

    def diagnostics(self,h):
        return dict(active=len(self.w), minimum=float(self.w.min()),
                    negative=float(np.maximum(-self.w,0).sum()),
                    effective=float(1/(self.w@self.w)),
                    sensitivity=float(h*np.abs(self.dw).sum()),
                    partition=float(abs(self.w.sum()-1)),
                    tangent_sum=float(h*abs(self.dw.sum())),
                    residual=float(self.residual), condition=float(self.condition),
                    steps=self.steps)


def soft(s):
    mx=s.max()
    r=np.exp(s-mx)
    n=r.sum()
    return r/n, mx+np.log(n)


def tangent(w,score):
    return w*(score-w@score)


def covariance(w,F):
    mu=w@F
    C=F-mu
    return mu,C,(C.T*w)@C


def polynomial(z,dz):
    x,y=z[...,0],z[...,1]
    dx,dy=dz[...,0],dz[...,1]
    u,v=x*x,y*y
    B=(x,y,u,x*y,v,u*x,u*y,x*v,v*y)
    dB=(dx,dy,2*x*dx,y*dx+x*dy,2*y*dy,3*u*dx,2*x*y*dx+u*dy,
        v*dx+2*x*y*dy,3*v*dy)
    return np.stack(B,axis=-1),np.stack(dB,axis=-1)


def newton(logr,F):
    """Damped dual Newton. At roundoff, use descent of the moment residual."""
    lam=np.zeros(F.shape[1])
    for it in range(81):
        w,obj=soft(logr+F@lam)
        mu,C,H=covariance(w,F)
        err=np.linalg.norm(mu,np.inf)
        if err<=TOL:
            return w,lam,C,H,it
        step=np.linalg.solve(H,mu)
        dec=mu@step
        need(np.isfinite(dec) and dec>0,"dual curvature")
        alpha=1.
        for _ in range(44):
            probe=lam-alpha*step
            v,cost=soft(logr+F@probe)
            if (cost<=obj-1.e-4*alpha*dec or
                    (dec<1.e-10 and np.linalg.norm(v@F,np.inf)<.85*err)):
                lam=probe
                break
            alpha*=.5
        else:
            raise Rejected("dual line search")
    raise Rejected("dual step budget")


def entropy(logr,dl,F,dF):
    w,lam,C,H,it=newton(logr,F)
    s=dl+dF@lam
    dlam=np.linalg.solve(H,-w@dF-C.T@(w*s))
    return w,tangent(w,s+F@dlam),H,it


def pearson(logr,dl,F,dF):
    """Minimum Pearson distance with the same moment equations, signed solution."""
    r,_=soft(logr)
    dr=tangent(r,dl)
    mu,C,H=covariance(r,F)
    dmu=dr@F+r@dF
    dC=dF-dmu
    cross=(C.T*r)@dC
    dH=(C.T*dr)@C+cross+cross.T
    beta=np.linalg.solve(H,-mu)
    dbeta=np.linalg.solve(H,-dmu-dH@beta)
    tilt=1+C@beta
    return r*tilt,dr*tilt+r*(dC@beta+C@dbeta),H,1


class Stencil:
    """Coordinates and directional derivatives, prepared once per screen query."""
    def __init__(self,P,dP,q,h,*,a=VAR,radius=RADIUS,mask=None):
        P=np.asarray(P,dtype=np.float64)
        dP=np.asarray(dP,dtype=np.float64)
        q=np.asarray(q,dtype=np.float64)
        need(P.ndim==3 and P.shape==dP.shape and P.shape[-1]==2 and
             min(P.shape[:2])>=5 and q.shape==(2,),"projection dimensions")
        need(h>0 and a>0 and radius>0 and np.isfinite(P).all() and
             np.isfinite(dP).all() and np.isfinite(q).all(),"projection inputs")
        z=(P-q)/h
        dz=dP/h
        r2=np.sum(z*z,axis=-1)
        active=r2<radius**2
        if mask is not None:
            need(mask.shape==active.shape and mask.dtype==np.bool_, "mask")
            active&=mask
        j,i=np.nonzero(active)
        self.index=(j,i)
        need(len(i)>0,"empty support")
        need(i.min()>=2 and j.min()>=2 and i.max()<P.shape[1]-2 and
             j.max()<P.shape[0]-2,"support at outer ring")
        self.h=h
        self.a=a
        r2=r2[j,i]
        dr2=2*(z[j,i]*dz[j,i]).sum(axis=1)
        self.logr=-r2/(2*a)+4*np.log1p(-r2/radius**2)
        self.dl=-dr2/(2*a)-4*dr2/(radius**2-r2)
        # Grid columns go along u, rows along v. Each row holds one support test.
        self.B,self.dB=polynomial(z[j,i],dz[j,i])
        N=np.stack([z[j,i+1],z[j,i-1],z[j+1,i],z[j-1,i]])
        dN=np.stack([dz[j,i+1],dz[j,i-1],dz[j+1,i],dz[j-1,i]])
        BN,dBN=polynomial(N,dN)
        self.F=self.B-.5*a*(BN.sum(axis=0)-4*self.B)
        self.dF=self.dB-.5*a*(dBN.sum(axis=0)-4*self.dB)
        v,u=P.shape[0]//2,P.shape[1]//2
        def approx(x):
            return .5*np.stack([x[v,u+1]-x[v,u-1],x[v+1,u]-x[v-1,u]],axis=-1)
        A,dA=approx(z),approx(dz)
        self.M=a*(A@A.T)
        self.dM=a*(dA@A.T+A@dA.T)

    def features(self,method):
        if method=="affine":
            F,dF=self.B.copy(),self.dB.copy()
            F[:,2:5]-=self.M[[0,0,1],[0,1,1]]
            dF[:,2:5]-=self.dM[[0,0,1],[0,1,1]]
        elif method=="quadratic":
            F,dF=self.F[:,:5],self.dF[:,:5]
        elif method=="short":
            F=np.column_stack((self.F[:,:5],self.B[:,5:]))
            dF=np.column_stack((self.dF[:,:5],self.dB[:,5:]))
        elif method in ("positive","signed"):
            F,dF=self.F,self.dF
        else:
            raise KeyError(method)
        return F,dF

    def fit(self,method="positive"):
        if method=="prior":
            w,_=soft(self.logr)
            return Kernel(self.index,w,tangent(w,self.dl),0.,1.,0)
        F,dF=self.features(method)
        need(len(F)>F.shape[1],"too few nodes")
        alg=pearson if method=="signed" else entropy
        try:
            w,dw,H,it=alg(self.logr,self.dl,F,dF)
            cond=np.linalg.cond(H)
        except np.linalg.LinAlgError as err:
            raise Rejected("singular solve") from err
        need(np.isfinite(cond) and cond<1.e14 and np.isfinite(dw).all(),"degenerate response")
        need(method=="signed" or w.min()>0, "nonpositive active weight")
        res=np.linalg.norm(w@F,np.inf)
        need(res<=TOL and abs(w.sum()-1)<=TOL,"constraint residual")
        need(self.h*max(abs(dw.sum()),np.linalg.norm(dw@F+w@dF,np.inf))<1.e-8,
             "linearized residual")
        return Kernel(self.index,w,dw,res,cond,it)
