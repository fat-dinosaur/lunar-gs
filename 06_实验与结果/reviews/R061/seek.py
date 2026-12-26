"""Numerical search only. The interval checker has no mpmath or optimization dependency."""
import json
from pathlib import Path
import warnings

import mpmath as mp
import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr


def coarse(m,both):
    def anti(t):
        return t*ndtr(t/.75)+.75/np.sqrt(2*np.pi)*np.exp(-.5*(t/.75)**2)
    def F(x):
        return anti(x+.5)-anti(x-.5)
    j = np.arange(2*m+1)
    x = j[:,None]/2+.25
    v = np.arange(0,m+3+1e-8,1/24)
    B = F(v+x)-F(v-x)
    A = (F(.5)-.5)*(B[:,:-1]-B[:,1:])
    T = .00445*np.sin(2.29*((j+1)//2))
    M = np.eye(len(j))
    if both:
        M[1:] *= .5
        M = np.vstack((M,M[1::2]-M[2::2]))
    M = np.vstack((M,-M))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads")
        lp = linprog(np.r_[np.zeros(A.shape[1]),1.],
                     A_ub=np.c_[M@A*1e4,-np.ones(len(M))], b_ub=M@T*1e4,
                     bounds=[(-1,1)]*A.shape[1]+[(0,None)],method="highs",
                     options={"threads":1,"primal_feasibility_tolerance":1e-10,
                              "dual_feasibility_tolerance":1e-10})
    if not lp.success:
        raise ValueError(lp.message)
    d = lp.fun/1e4
    w = lp.x[:-1]
    z = -lp.ineqlin.marginals@M
    switches = v[np.flatnonzero(np.diff(np.sign(w)))+1]
    active = np.flatnonzero(abs(z)>1e-6)
    profile = np.rint(((A@w-T)/d)[active]).astype(int)
    if len(active)!=len(switches)+1:
        raise ValueError("unexpected grid active set")
    return [int(i) for i in active], [int(i) for i in profile], [*switches,d]


def refined(m,both):
    ii,pattern,initial = coarse(m,both)
    mp.mp.dps = 64
    sigma = mp.mpf(3)/4
    def P(t):
        return mp.ncdf(t/sigma)
    def F(t):
        def Q(x):
            return x*P(x)+sigma*mp.npdf(x/sigma)
        return Q(t+.5)-Q(t-.5)
    def K(t):
        return P(t+.5)-P(t-.5)
    c = F(.5)-.5
    xs = [mp.mpf(i)/2+.25 for i in ii]
    center = [c*(1-2*F(x))-mp.mpf(".00445")*mp.sin(mp.mpf("2.29")*((i+1)//2))
              for i,x in zip(ii,xs)]
    x = mp.matrix(initial)
    n = len(ii)
    for k in range(12):
        r,J = mp.matrix(center),mp.matrix(n)
        for i,b in enumerate(xs):
            for j in range(n-1):
                t = x[j]
                r[i] += (-1)**j*2*c*(F(t+b)-F(t-b))
                J[i,j] = (-1)**j*2*c*(K(t+b)-K(t-b))
            J[i,n-1] = -pattern[i]
            r[i] -= pattern[i]*x[n-1]
        if max(map(abs,r)) < mp.mpf("1e-53"):
            break
        x -= mp.lu_solve(J,r)
    else:
        raise ValueError("seed search did not converge")
    # Obtain a left annihilator by QR on the switch columns, with free normalization.
    Q,_ = mp.qr(J[:,:n-1])
    z = Q[:,n-1]
    z /= mp.sign(z[0])*sum(map(abs,z))
    fixed = lambda t:int(mp.nint(t*10**44))
    print(m,"rho" if both else "tau",ii,pattern,mp.nstr(x[n-1],27),flush=True)
    return dict(m=m,both=both,ii=ii,t=[fixed(x[j]) for j in range(n-1)],
                z=[fixed(y) for y in z])


if __name__=="__main__":
    result = [refined(m,b) for m in (4,8) for b in (False,True)]
    target = Path(__file__).with_name("witnesses.json")
    raw = (json.dumps(result,sort_keys=True,indent=2)+"\n").encode("ascii")
    if target.exists():
        if target.read_bytes()!=raw:
            raise ValueError("different search result, run prove.py on the committed witness")
    else:
        with target.open("xb") as f:
            f.write(raw)
