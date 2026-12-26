"""Exploratory centered-difference candidates, no certificate relies on float roots."""
import numpy as np
from scipy.optimize import root
from scipy.special import ndtr

def K(x):
    return ndtr((x+.5)/.75)-ndtr((x-.5)/.75)

def F(x):
    def raw(u):
        return .75*(u*ndtr(u)+np.exp(-.5*u*u)/np.sqrt(2*np.pi))
    return raw((x+.5)/.75)-raw((x-.5)/.75)

def try_root(m,s,r):
    j = np.arange(-m,m+1)
    def get(t):
        nodes = .25+np.r_[-t[::-1],[0.] if s==1 else [],t]
        jump = -2*(-1.)**np.arange(nodes.size)
        def B(x): return 1+F(x[...,None]-nodes)@jump
        return nodes,B
    def loss(t):
        _,B=get(t)
        return (B(j) - s*B(j+.5))[m:]
    trial = root(loss,r)
    if not trial.success or not np.allclose(loss(trial.x),0,atol=1e-8):return
    t = np.sort(abs(trial.x))
    if not np.allclose(loss(t),0,atol=1e-8):return
    nodes,B=get(t)
    h = 1.*(j==1) - 1.*(j==-1)
    l,r = [K(nodes[:,None]-j-a) for a in (0,.5)]
    p = np.linalg.lstsq(l-s*r,-s*r@h,rcond=None)[0]
    c = np.stack([p,s*(h-p)],axis=1).ravel()
    z = np.convolve(c,[1.,1.])
    z=z[abs(z)>1e-8]
    changes = np.sum(z[:-1]*z[1:]<0)
    a = (B(j)[m+1]-B(j)[m-1])/4
    test = .5*(np.r_[nodes[0]-1,nodes]+np.r_[nodes,nodes[-1]+1])
    Q = K(test[:,None]-j)@p + K(test[:,None]-j-.5)@(s*(h-p))
    side = Q*(-1.)**np.arange(len(test))*np.sign(a)
    print(m,s,"value",a,"r",t,"changes",changes,"want",len(nodes),
          "min",side.min(),"noise",abs(c).sum()/2,
          "res",abs((l-s*r)@p+s*r@h).max())

if __name__=="__main__":
    for m in (1,2,3,4,8):
        for s in [-1,1]:
            for shift in (.5 if s<0 else .9,):
                try_root(m,s,np.arange(m+1)+shift)
