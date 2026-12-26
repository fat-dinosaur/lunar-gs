"""Candidate search only. Every number is untrusted by check.py."""
from pathlib import Path
import json
import sys
import warnings

import mpmath as mp
import numpy as np
from scipy.optimize import OptimizeWarning, linprog

mp.mp.dps = 185
Q = 10**120
EPS = ["zero","critical","2^-10","2^-28"]


def noise(r,k):
    return [mp.mpf(0),(3-2*mp.sqrt(2))**r,mp.mpf(2)**(-10),mp.mpf(2)**(-28)][k]


def scaled(x):
    return int(mp.nint(Q*x))


def alternating(r):
    # Interpolation nodes approximate the extrema of a geometric Chebyshev tail.
    a = mp.mpf(".169")
    z = []
    for i in range(r+1):
        theta = mp.pi*i/(2*r+1)
        for _ in range(18):
            phase = mp.atan2(a*mp.sin(2*theta),1-a*mp.cos(2*theta))
            theta = (mp.pi*i-2*phase)/(2*r+1)
        z.append(scaled(mp.cos(theta)))
    A = mp.matrix(r+1)
    b = mp.matrix(r+1,1)
    for i,num in enumerate(z):
        x = mp.mpf(num)/Q
        w = 2*mp.asin(x/mp.sqrt(2))
        for j in range(r):
            A[i,j] = x*mp.sin((j+1)*w)/(5*mp.sin(w))
        b[i] = x*w/(5*mp.sin(w))
        A[i,r] = (-1)**i
    sol = mp.lu_solve(A,b)
    p = [scaled(sol[j]) for j in range(r)]
    for k in (0,1,2,3):
        if (k==2 and r>4) or (k==3 and r>8):
            continue
        eps = noise(r,k)
        rhs = mp.matrix([eps*mp.sign(y) for y in p]+[1])
        v = mp.lu_solve(A.T,rhs)
        value = mp.fdot(b,v)
        print("ALT",r,EPS[k],mp.nstr(value,14),mp.nstr(sum(map(abs,v)),8),flush=True)
        yield dict(r=r,eps=EPS[k],z=z,p=p,
                   mu=None if k==0 else [scaled(x) for x in v])


def discrete(r,k,n=2400):
    # Scaling changes only the proposal, never the certified interval.
    z = np.cos(np.arange(n)*np.pi/(2*n))
    w = 2*np.arcsin(z/np.sqrt(2))
    V = (z/(5*np.sin(w)))*np.sin(np.outer(np.arange(1,r+1),w))
    f = z*w/(5*np.sin(w))
    C = np.vstack([np.ones(2*n),np.block([[V,-V],[-V,V]])])
    eps = float(noise(r,k))
    M = 100. if k==3 else 1.
    scale = 2.**14 if k==3 else 1/eps
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        fit = linprog(-M*np.r_[f,-f],C,np.r_[scale,(scale*eps)*np.ones(2*r)],method="highs-ds",
                      options=dict(threads=1,dual_feasibility_tolerance=1e-10,
                                   primal_feasibility_tolerance=1e-10))
    if not fit.success:
        raise ArithmeticError(str(fit.message))
    dual = -fit.ineqlin.marginals/M
    p = dual[1:r+1]-dual[r+1:]
    v = (fit.x[:n]-fit.x[n:])/scale
    grid = np.cos(np.arange(25001)*np.pi/50000)
    x = 2*np.arcsin(grid/np.sqrt(2))
    residual = (x-p@np.sin(np.outer(np.arange(1,r+1),x)))*grid/(5*np.sin(x))
    upper = np.max(abs(residual))+eps*np.sum(abs(p))
    lower = float(v@f)/max(1,np.max(abs(V@v))/eps,np.sum(abs(v)))
    print("LP",r,EPS[k],lower,upper,upper/lower-1,sum(v!=0),flush=True)
    return dict(r=r,eps=EPS[k],z=[scaled(mp.mpf(y)) for y in z[v!=0]],
                p=[scaled(mp.mpf(y)) for y in p],mu=[scaled(mp.mpf(y)) for y in v[v!=0]])


def run():
    rows = []
    for r in (4,8,16,32,64):
        rows.extend(alternating(r))
        for k in (2,3):
            if (k==2 and r>4) or (k==3 and r>8):
                rows.append(discrete(r,k))
    return sorted(rows,key=lambda x:(x["r"],EPS.index(x["eps"])))


if __name__=="__main__":
    obj = run()
    target = Path(__file__).with_name("witness.json")
    data = (json.dumps(obj,separators=(",",":"),sort_keys=True)+"\n").encode()
    if not target.exists():
        with target.open("xb") as f:
            f.write(data)
    elif data!=target.read_bytes():
        print("candidate bytes differ, verify the committed witnesses separately",file=sys.stderr)
