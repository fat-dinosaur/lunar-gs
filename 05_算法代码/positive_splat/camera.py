"""Analytic E015 local target, smooth projection, ray and Jacobian controls."""
import numpy as np

from moment import VAR, Kernel, tangent, soft

SURFACES = ((.19,-.26,0.,0.,0.),(-.22,.28,.038,-.021,-.034),(.31,.08,-.028,.037,.045))
ANGLES = ((12,0),(32,51),(42,141))
PHASE = ((0.,0.),(.5,.5),(.11,-.29),(-.43,.17),(.25,.4),(-.06,-.47),(.38,-.23),(-.32,.31))
STEPS = (.5,.25,.125,.0625,.03125)
FREQ = np.array([[1.2,-.4],[-1.8,2.15],[3.1,1.45]])
BIAS = np.array([.7,-.85,1.42])
AMP = np.array([.22,.16,.08])
D = 60.
CONTROL = ("ellipse","ray","spline")


def lattice(h,n=18):
    a=h*np.arange(-n,n+1,dtype=float)
    return np.stack(np.meshgrid(a,a),axis=-1)


def material(x,h=0.):
    # h=0 is the unblurred physical field.
    amp=AMP*np.exp(-.5*VAR*h*h*np.sum(FREQ*FREQ,axis=1))
    arg=x@FREQ.T+BIAS
    return .49+np.sin(arg)@amp,(np.cos(arg)*amp)@FREQ


def fixed_target(x,dx,h):
    y,g=material(x,h)
    return np.array([float(y),float(g@dx)])


def shape(k,x):
    if k==0:
        return np.ones(x.shape[:-1]),np.zeros_like(x)
    if k==1:
        v=np.array([1.,-.4])
        return x@v,np.broadcast_to(v,x.shape)
    if k!=2:
        raise KeyError(k)
    v=np.array([.67,-.45])
    phase=.21+x@v
    return np.cos(phase),-np.sin(phase)[...,None]*v


class Camera:
    def __init__(self,surface,angle,field):
        px,py,xx,xy,yy=SURFACES[surface]
        self.p=np.array([px,py])
        self.K=np.array([[xx,xy],[xy,yy]])
        theta,phi=np.deg2rad(ANGLES[angle])
        self.tilt=np.sin(theta)
        self.up=np.cos(theta)
        self.v=np.array([np.cos(phi),np.sin(phi)])
        self.A=np.array([self.up*self.v,[-self.v[1],self.v[0]]])
        self.b=np.array([-self.tilt,0.])
        self.field=field

    def project(self,x,t=0.):
        velocity,gradient=shape(self.field,x)
        Kx=x@self.K
        z=x@self.p+.5*(Kx*x).sum(axis=-1)+t*velocity
        dz=self.p+Kx+t*gradient
        w=D-x@(self.tilt*self.v)-self.up*z
        if w.min()<=0:
            raise ArithmeticError("camera plane")
        inv=1/w[...,None]
        P=(x@self.A.T+z[...,None]*self.b)*(D*inv)
        ray=(D*self.b+P*self.up)*inv
        dP=ray*velocity[...,None]
        base=self.tilt*self.v+self.up*dz
        J=(D*(self.A+self.b[:,None]*dz[...,None,:])+P[...,None]*base[...,None,:])*inv[...,None]
        # Differentiate the two Jacobian factors at fixed material nodes.
        dJ=ray[...,None]*gradient[...,None,:]+(
            dP[...,None]*base[...,None,:]+self.up*velocity[...,None,None]*J)*inv[...,None]
        return P,dP,J,dJ

    def truth(self,q,h,t=0.):
        x=np.zeros(2)
        for _ in range(15):
            P,dP,J,_=self.project(x,t)
            if np.linalg.norm(P-q,np.inf)<4.e-15:
                dx=np.linalg.solve(J,-dP)
                return x,dx,fixed_target(x,dx,h),fixed_target(x,dx,0.)
            x-=np.linalg.solve(J,P-q)
        raise ArithmeticError("inverse did not converge")


def area_nodes(h):
    pts,w=np.polynomial.legendre.leggauss(3)
    for i in range(3):
        for j in range(3):
            yield .45*h*np.array([pts[i],pts[j]]),.25*w[i]*w[j]


def normal(coord,dcoord,index):
    x=coord.reshape(-1,2)
    dx=dcoord.reshape(-1,2)
    w,_=soft(-.5*(x*x).sum(axis=1)/VAR)
    dw=tangent(w,-(dx*x).sum(axis=1)/VAR)
    return Kernel(index,w,dw,0.,1.,0)


def bs(x):
    u=np.abs(x)
    # Value and signed derivative of the central B-spline of degree three.
    val=np.where(u<1,2/3-u*u+.5*u**3,np.maximum(2-u,0)**3/6)
    grad=np.where(u<1,-2*u+1.5*u*u,-.5*np.maximum(2-u,0)**2)
    return val,grad*np.sign(x)


def broad(x):
    v,w=bs(x)
    a,b=bs(x+1)
    c,d=bs(x-1)
    extra=.5*(VAR-1/3)
    return v+extra*(a+c-2*v),w+extra*(b+d-2*w)


def spline(x,dx,index):
    c=x.reshape(-1,2)
    val,grad=broad(c)
    d=grad*dx
    w=val[:,0]*val[:,1]
    dw=d[:,0]*val[:,1]+d[:,1]*val[:,0]
    return Kernel(index,w,dw,0.,1.,0)


class Controls:
    def __init__(self,grid,projected,h):
        self.index=np.where(np.ones(grid.shape[:2],bool)[1:-1,1:-1])
        self.index=tuple(a+1 for a in self.index)
        self.x=grid[self.index]
        self.h=h
        self.P,self.dP,J,self.dJ=(v[self.index] for v in projected)
        self.inv=np.linalg.inv(J)

    def evaluate(self,q,X,dX):
        ray=(self.x-X)/self.h
        delta=-dX/self.h
        yield "ray",normal(ray,np.broadcast_to(delta,ray.shape),self.index)
        yield "spline",spline(ray,delta,self.index)
        def apply(mat,v):
            return np.einsum("nij,nj->ni",mat,v)
        s=apply(self.inv,(self.P-q)/self.h)
        ds=apply(self.inv,self.dP/self.h-apply(self.dJ,s))
        yield "ellipse",normal(s,ds,self.index)
