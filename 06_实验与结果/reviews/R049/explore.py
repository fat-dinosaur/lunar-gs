"""Uncertified exploration of alternating edge averages and prescribed zeros."""
from math import comb
import numpy as np
from scipy.special import ndtr


def kernel(x):
    x = np.abs(x)
    return ndtr((.5-x)/.75)-ndtr((-.5-x)/.75)


def trial(m, s, weights):
    j = np.arange(-m, m+1)
    k = np.arange(-m,m)
    h = (-1.)**j * np.convolve(weights,[1.,1.])
    t = j+.25 if s < 0 else k+.75
    L = kernel(t[:,None]-j)
    R = kernel(t[:,None]-j-.5)
    a, b = L-s*R, -s*(R@h)
    if s>0:
        a = np.vstack((a, np.eye(len(j))[m]))
        b = np.r_[b, h[m]/2]
    p = np.linalg.solve(a,b)
    return p, h


def weights(m, r):
    # Symmetric neighborhood of 2*r edges. m-1 is the largest permitted r.
    co = np.array([comb(2*r-1,i) for i in range(2*r)]) / (2.**(2*r-1))
    return np.pad(co,m-r)


def inspect(m, s, p, h):
    j2 = np.arange(-2*m,2*m+2)/2
    c = np.column_stack([p,s*(h-p)]).ravel()
    box = np.convolve(c,[1.,1.])
    nz = box[abs(box)>1.e-16]
    changes = np.sum(nz[1:]*nz[:-1] < 0)
    x = np.arange(-m-7,m+8,.001)
    y = kernel(x[:,None]-j2) @ c
    roots = x[:-1][y[1:]*y[:-1] < 0]
    return np.sum(abs(y))*.0005, changes, roots, box


if __name__ == "__main__":
    for m in (4,8):
        for s in (1,-1):
            for r in range(1,m):
                p,h = trial(m,s,weights(m,r))
                u,v,roots,z = inspect(m,s,p,h)
                print(m,s,r,"trap",u, "box changes",v, "roots",np.round(roots,3))
                if r==m-1:
                    print("box",np.round(z,7))
                    print("p",p)
