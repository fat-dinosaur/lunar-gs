"""E015 exploratory alternatives from R043 and a cubic interpolation control.

Material grid labels, projected nodes and their motion are the only inputs.
Coordinates hereafter are divided by h, including the velocities of the nodes.
"""
import numpy as np
from camera import broad
from moment import Kernel, VAR, need, soft, tangent, covariance

FAST=("center2","soft2","soft_next","soft_twice","cubic1","cubic2")


def solve(A,dA,b,db):
    x=np.linalg.solve(A,b)
    dx=np.linalg.solve(A,db-dA@x)
    return x,dx


def starts(z,dz,soft_start):
    """Estimate material coordinates in relative grid cells."""
    y,x=np.array(z.shape[:2])//2
    if not soft_start:
        A=.5*np.stack([z[y,x+1]-z[y,x-1],z[y+1,x]-z[y-1,x]],axis=1)
        dA=.5*np.stack([dz[y,x+1]-dz[y,x-1],dz[y+1,x]-dz[y-1,x]],axis=1)
        b,db=z[y,x],dz[y,x]
    else:
        r2=(z*z).sum(axis=-1)
        j,i=np.where(r2<36.)
        need(j.min()>0 and i.min()>0 and j.max()<2*y and i.max()<2*x,"prior clipped")
        labels=np.column_stack((i-x,j-y))
        r2=r2[j,i]
        dr2=2*np.sum(z[j,i]*dz[j,i],axis=-1)
        w,_=soft(-.5*r2/VAR+4*np.log1p(-r2/36.))
        dw=tangent(w,-.5*dr2/VAR-4*dr2/(36.-r2))
        def column(a,b):
            c=(z[j+a,i+b]-z[j-a,i-b])*.5
            dc=(dz[j+a,i+b]-dz[j-a,i-b])*.5
            return w@c,dw@c+w@dc
        u,du=column(0,1)
        v,dv=column(1,0)
        A,dA=np.column_stack((u,v)),np.column_stack((du,dv))
        b=w@z[j,i]-A@(w@labels)
        db=dw@z[j,i]+w@dz[j,i]-dA@(w@labels)-A@(dw@labels)
    s,ds=solve(A,dA,-b,-db)
    return A,dA,s,ds


def nodes(z,s,ds):
    y,x=np.array(z.shape[:2])//2
    i,j=np.floor(s).astype(int)
    a=np.arange(-2,4)
    I,J=np.meshgrid(a+i,a+j)
    labels=np.column_stack((I.ravel(),J.ravel()))
    need(np.all(abs(labels)<np.array([x,y])),"spline reaches boundary")
    w,b=broad(labels-s)
    d=-b*ds
    return (J.ravel()+y,I.ravel()+x), w[:,0]*w[:,1], d[:,0]*w[:,1]+w[:,0]*d[:,1]


def moments(z,dz,s,ds):
    (j,i),w,dw=nodes(z,s,ds)
    def heat(a):
        center=a[j,i]
        return (1+2*VAR)*center-.5*VAR*(a[j,i-1]+a[j,i+1]+a[j-1,i]+a[j+1,i])
    F,dF=heat(z),heat(dz)
    m,C,H=covariance(w,F)
    dm=dw@F+w@dF
    dC=dF-dm
    cross=(C.T*w)@dC
    dH=cross+cross.T+(C.T*dw)@C
    return (j,i),w,dw,F,dF,m,dm,C,dC,H,dH


def basis(s):
    # Lagrange values and first two derivatives on nodes -1,0,1,2.
    v=np.array([s*(s-1)*(s-2),(s+1)*(s-1)*(s-2),(s+1)*s*(s-2),(s+1)*s*(s-1)])
    b=np.array([3*s*s-6*s+2,3*s*s-4*s-1,3*s*s-2*s-2,3*s*s-1])
    c=np.array([6*s-6,6*s-4,6*s-2,6*s])
    d=np.array([-6.,2.,-2.,6.])
    return v/d,b/d,c/d


def cubic_step(z,dz,s,ds):
    # Fixed central stencil on the known material lattice. No ray labels.
    y,x=np.array(z.shape[:2])//2
    p=z[y-1:y+3,x-1:x+3].reshape(16,2)
    dp=dz[y-1:y+3,x-1:x+3].reshape(16,2)
    u,du,ddu=basis(s[0])
    v,dv,ddv=basis(s[1])
    tensor=lambda u,v: np.outer(v,u).ravel()
    w=tensor(u,v)
    L=np.array([tensor(du,v),tensor(u,dv)])
    mixed=tensor(du,dv)
    dL=np.array([ds[0]*tensor(ddu,v)+ds[1]*mixed,ds[0]*mixed+ds[1]*tensor(u,ddv)])
    A=(L@p).T
    dA=(dL@p+L@dp).T
    d,dd=solve(A,dA,w@p,w@dp+A@ds)
    return s-d,ds-dd


def fast(P,dP,q,h,method):
    need(method in FAST, "algorithm")
    z=(P-q)/h
    dz=dP/h
    A,dA,s,ds=starts(z,dz,method.startswith("soft"))
    condition=float(np.linalg.cond(A))
    if method.startswith("cubic"):
        for i in range(int(method[-1])):
            s,ds=cubic_step(z,dz,s,ds)
        ix,w,dw=nodes(z,s,ds)
        residual=0.
        steps=i+1
    else:
        steps={"soft_next":1,"soft_twice":2}.get(method,0)
        for _ in range(steps):
            _,_,_,_,_,m,dm,*other=moments(z,dz,s,ds)
            d,dd=solve(A,dA,m,dm)
            s,ds=s-d,ds-dd
        if method=="soft_twice":
            ix,w,dw=nodes(z,s,ds)
            residual=0.
        else:
            ix,t,dt,F,dF,m,dm,C,dC,H,dH=moments(z,dz,s,ds)
            beta,dbeta=solve(H,dH,-m,-dm)
            tilt=1+C@beta
            w=t*tilt
            dw=dt*tilt+t*(dC@beta+C@dbeta)
            residual=float(np.max(abs(w@F)))
            condition=max(condition,float(np.linalg.cond(H)))
            need(residual<=1.e-12 and np.max(abs(dw@F+w@dF))*h<1.e-9,"moment residual")
    need(w.min()>=0 and np.isfinite(dw).all(),"negative or nonfinite")
    need(abs(w.sum()-1)<1.e-12 and h*abs(dw.sum())<1.e-9, "partition failed")
    return Kernel(ix,w,dw,residual,condition,steps)
