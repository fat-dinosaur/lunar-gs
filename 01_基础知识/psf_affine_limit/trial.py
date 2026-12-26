"""Floating exploration only. Real line convolution via antiderivative."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import root

sigma = .75
def F(x):
    def psi(u):
        return u*ndtr(u/sigma)+sigma*np.exp(-.5*(u/sigma)**2)/np.sqrt(2*np.pi)
    return psi(x+.5)-psi(x-.5)


def K(x):
    return ndtr((x+.5)/sigma)-ndtr((x-.5)/sigma)


def val(x,r,start=1.):
    q = np.asarray(x)[:,None]
    t = np.asarray(r)[None,:]
    signs = (-1.)**np.arange(len(r)) * start
    B = start*(2*F(q[:,0])-1)+2*(F(t-q)-F(t+q))@signs
    J = 2*(K(t-q)-K(t+q))*signs
    return B,J


def line(m,half=False,fac=.5):
    x = np.arange(1,2*m+2)/2 if half else np.arange(.5,m+1)
    n = len(x)-1
    def equations(rt):
        a,b=val(x,rt[:-1])
        return a-2*x*rt[-1],np.column_stack([b,-2*x])
    res=root(equations,np.r_[x[:-1]+fac*(x[1]-x[0]),1/(2*m+2)],jac=True,tol=1e-11)
    if np.max(np.abs(res.fun))>1e-10 or np.min(np.diff(np.r_[0,res.x[:-1]]))<1e-4:
        return
    jac=equations(res.x)[1]
    p=-np.linalg.inv(jac)[-1]
    r,T=res.x[:-1],res.x[-1]
    if p[-1]<0:
        return
    y=val(np.arange(m+1),r)[0]/2
    print(m,'half=',half,'T',T,'z',1.25*T,'cond',np.linalg.cond(jac))
    print('r',r,'p',p,'dy',np.diff(y))
    print('cost',np.sum(np.abs(p)), 'poly',np.cumsum(p[::-1]))
    return res.x

if __name__=='__main__':
    np.set_printoptions(precision=9)
    for m in (4,8):
        for half in (False,True):
            for fac in (.0,.2,.5,-.2,-.4,-.7,.7):
                if line(m,half,fac) is not None:
                    break
