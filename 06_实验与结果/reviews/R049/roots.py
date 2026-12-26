"""Exploratory bang-bang primal and central-pair dual. No rigour from f64 alone."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import root
from explore import kernel, inspect, weights, trial


def cdf(x):
    def base(z):
        return z*ndtr(z/.75)+.75/np.sqrt(2*np.pi)*np.exp(-.5*(z/.75)**2)
    return base(x+.5)-base(x-.5)


def primal(m, verbose=False):
    j = np.arange(-m,m+1)
    jumps = -2*(-1.)**j
    def nodes(radius):
        return .25 + np.r_[-radius[::-1], 0., radius]
    def b(x,r):
        return (-1.)**m + cdf(x[:,None] - nodes(r)) @ jumps
    def eq(r):
        return (b(j,r) + b(j+.5,r))[m+1:]
    result = root(eq,np.arange(1.,m+1),tol=1.e-12)
    r = result.x
    t = nodes(r)
    h = (-1.)**j * np.convolve(weights(m,1), [1.,1.])
    L = kernel(t[:,None]-j)
    R = kernel(t[:,None]-j-.5)
    p = np.linalg.solve(L+R,R@h)
    p = (p + (h-p)[::-1])/2
    edges = -np.diff(b(j,r)) * (-1.)**j[:-1]/2
    result = inspect(m,-1,p,h)
    if verbose:
        print(m,"r",r,"eq",max(abs(eq(r))))
        print("edges",edges[m:])
        print("p",p)
        print("box",result[3])
        print("trap",result[0],result[1], result[2])
    return r,t,p,h,edges


if __name__ == "__main__":
    for m in (2,3,4,5,6,8,10,12):
        primal(m, True)
