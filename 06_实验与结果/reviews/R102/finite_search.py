"""Generate trial witnesses only. All reported bounds use finite_check.py."""
from __future__ import annotations
import argparse
import json
import math
import os
import time
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from scipy.optimize import linprog, OptimizeWarning
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected: .*threads.*", category=OptimizeWarning)

def columns(r):
    # sin(v) T_j(1+2 cos v), sine recurrence
    F = [[0]*r for _ in range(r)]
    F[0][0] = 1
    for j in range(1,r):
        for n in range(r):
            F[j][n] = (1 if j==1 else 2)*(F[j-1][n]+(F[j-1][n-1] if n else 0)
                    +(F[j-1][n+1] if n+1<r else 0))-(F[j-2][n] if j>1 else 0)
    return F

def lp(c, A, rhs, E=None, d=None, b=None):
    ans = linprog(c,A_ub=A,b_ub=rhs,A_eq=E,b_eq=d,bounds=b,method="highs-ds",
             options={"threads":1,"time_limit":60,
                      "primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not ans.success:
        raise RuntimeError(ans.message)
    return ans

def low(r, m, K, u, steps):
    xi = np.arange(1,m+1)*math.pi/(2*m)
    V = np.sin(xi)*np.cos(np.outer(np.arange(r), np.arccos(np.clip(2*np.cos(xi)-1,-1,1))))
    rhs = np.column_stack([V,np.zeros(r)])
    norm = np.r_[np.zeros(m),1.]
    grid = np.arange(1,2*m)*K
    for i in range(steps+1):
        A = np.sin(np.outer(grid/K,xi))
        A = np.column_stack([np.vstack([A,-A]),-np.ones(2*len(grid))])
        ans = lp(norm,A,np.zeros(len(A)),rhs,u,[(None,None)]*m+[(0,None)])
        weights = ans.x[:-1]
        v = np.zeros(4*m*K)
        v[1:m+1] = weights
        curve = -np.fft.rfft(v).imag
        mx = np.max(np.abs(curve))
        print("lo",i,len(grid),ans.fun,mx, "peak",1/mx, flush=True)
        if mx <= ans.fun+2e-6:
            break
        peaks = np.where((np.abs(curve)>ans.fun+2e-6)&
                 (np.abs(curve)>=np.abs(np.roll(curve,1)))&
                 (np.abs(curve)>=np.abs(np.roll(curve,-1))))[0]
        grid = np.union1d(grid,peaks)
    return [int(round(a*10**16)) for a in weights]

def odd_coordinates(F,U):
    r=len(F)
    o=np.arange(1,U,2)
    unit=2**(4*r+128)
    import mpmath
    mpmath.mp.prec=4*r+256
    p=int(mpmath.pi*unit)
    mat=np.zeros((r,U//2))
    for l,ell in enumerate(o.tolist()):
        row=[((unit*n*(-1)**(n//2))//(ell*ell-n*n)) if n%2==0 else 0 for n in range(1,r+1)]
        for j in range(r):
            z=-(-1)**l*4*sum(x*y for x,y in zip(row,F[j]))
            if ell<=r:
                z+= p*F[j][ell-1]
            mat[j,l]=z/p
    return mat

def kernel(t,U):
    # Odd integer t omitted
    n=np.arange(1,U,2)
    k=(4/math.pi*t*np.cos(math.pi*t/2))[:,None]/(n[None,:]**2-t[:,None]**2)
    k[:,1::2]*=-1
    return k

def remez(r,m,steps=12):
    q=3-2*math.sqrt(2)
    F=columns(r)
    u=np.array([(-1)**i*r*q**r*sum(row) for i,row in enumerate(F)])
    xi=np.arange(1,m+1)*math.pi/(2*m)
    W=np.sin(xi)*np.cos(np.outer(np.arange(r), np.arccos(np.clip(2*np.cos(xi)-1,-1,1))))
    n=m-r+1
    enc=np.linspace(r*math.sqrt(2),2*m,16*m)
    t=np.arccos(np.clip(2/((enc/r)**2-1)-1,-1,1))
    w=np.arccos((1+np.cos(t))/2)
    ph=(w*enc-r*t)/math.pi
    goals=np.arange(n)+(0.1+(ph[-1]-n+0.4)*(np.arange(n)/n))
    x=np.interp(goals,ph,enc)
    s=(-1)**np.arange(n)
    rhs=np.r_[u,np.zeros(n)]
    for i in range(steps):
        A=np.vstack([W,np.sin(np.outer(x,xi))])
        A=np.column_stack([A,np.r_[np.zeros(r),s]])
        vals=np.linalg.solve(A,rhs)
        c=vals[:-1]
        curve=-np.fft.rfft(np.r_[0,c],4*m*128).imag
        peaks=np.where((abs(curve)>=abs(np.roll(curve,1)))&(abs(curve)>abs(np.roll(curve,-1)))&
                         (np.arange(len(curve))>128*r)&(abs(curve)>1e-6))[0]
        print("remez", r,m,i,len(peaks),vals[-1],np.max(abs(curve)),1/np.max(abs(curve)),flush=True)
        if np.max(abs(curve))<=abs(vals[-1])+1e-7:
            return [int(round(a*10**16)) for a in c]
        if len(peaks)!=n: raise RuntimeError("lost extrema")
        x=peaks/128.
        A=np.outer(x,xi)
        x+=(np.cos(A)@(c*xi))/(np.sin(A)@(c*xi*xi))
    return [int(round(a*10**16)) for a in c]
def direct(r,m,K):
    lo=remez(r,m)
    F=columns(r)
    q=3-2*math.sqrt(2)
    u=np.array([r*q**r*sum(row) for row in F])
    A=odd_coordinates(F,2*m)
    V=-np.fft.rfft(np.r_[0,np.array(lo)/1e16],4*m*K).imag
    nodes=np.where((abs(V)>=abs(np.roll(V,1)))&(abs(V)>abs(np.roll(V,-1)))&
                        (np.arange(len(V))>K*r)&(abs(V)>1e-2))[0]
    assert len(nodes)==m-r+1
    odd=nodes%(2*K)==K
    B=np.zeros((len(nodes),m))
    B[~odd]=kernel(nodes[~odd]/K,2*m)
    B[odd,(nodes[odd]//K-1)//2]=1.
    block=np.column_stack([A.T,-B.T])
    block=np.vstack([block,np.r_[u,np.zeros(len(nodes))]])
    sol=np.linalg.solve(block,np.r_[np.zeros(m),1.])
    lam=sol[:r]
    c=sol[r:]
    print('dual nodes',len(nodes),max(abs(lam)),sum(abs(c)),flush=True)
    spec=dict(R=r,M=m,K=K,N=2*m,U=4*m,lo=lo,lam=[int(round(a*10**16)) for a in lam],
                pts=[[int(n),int(round(v*10**16))] for n,v in zip(nodes,c) if abs(v)>1e-16 and n%(2*K)!=K])
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,required=True)
    ap.add_argument("--radii",nargs="+",type=int,default=[4,8,16,32,64])
    args=ap.parse_args()
    saved=[]
    for r in args.radii:
        t=time.perf_counter()
        obj=direct(r,32*r,64)
        obj["last_w"]=True
        if r>=16:
            # Auxiliary interpolant realizes the next-to-last W coordinate.
            aux=np.zeros(r)
            aux[-2:]=[0.5,-0.5]
            obj["aux"]=low(r,8*r,32,aux,0)
        saved.append(obj)
        print("R",r,"seconds",time.perf_counter()-t,flush=True)
    args.out.write_text("[\n"+",\n".join(json.dumps(rec,separators=(',',':')) for rec in saved)
                        +"\n]\n",encoding="ascii")
if __name__=="__main__":
    main()
