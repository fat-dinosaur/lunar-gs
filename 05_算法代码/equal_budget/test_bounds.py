"""Analytic fixtures fixed before running the old development groups."""
import bootstrap
import sys
import numpy as np
from equal_budget.bounds import block_bounds, max_ratio, bellec, product
from guarded_detail.operators import need


def test():
    verify = np.testing.assert_allclose
    # K(t) nonnormal nilpotent, trace and v zero. Endpoint-only underestimates.
    D = np.diag([1.,0.]) @ np.array([[0.,1.],[1.,0.]])
    L = [np.diag([1.,.5]),np.diag([.5,1.])]
    blocks = np.array([[np.linalg.norm(i.T@D@j,2)**2 for j in L] for i in L])
    z = np.zeros(2)
    peak = bellec(np.array([.5,.5]),z,z,blocks,1.,0.,1.)
    verify(peak/3.75,25/16,atol=2e-15,rtol=1e-14)
    beta = np.array([1.,2.])
    numer = product(beta,np.array([4.,3.]))+product(np.ones(2),np.array([2.,6.]))
    verify(max_ratio(beta,*numer),9-2*np.sqrt(2.),rtol=1e-14)
    # Signed, non-commuting and rank deficient factors, direct singular values.
    W = np.array([[1.,2.,0.],[0.,1.,-1.],[2.,4.,0.]])
    Q = np.array([np.eye(3),np.diag([1.,2.,0.])])
    J = np.diag([-1.,1.,1.])
    fac = [np.diag([1.,.5,2.]), np.array([[.4,0,0],[.2,.9,0],[0,0,1.]])]
    A = np.stack([W@f for f in fac])
    C = np.stack([J@W@Q@f for f in fac])
    norms = block_bounds(A@A.transpose(0,2,1),C@C.swapaxes(-1,-2))
    worst = 0.
    for i in range(2):
        for j in range(2):
            k = C[i].swapaxes(-1,-2)@A[j]
            want = np.linalg.norm(k,2,axis=(-2,-1))**2
            need(np.all(norms[i,j]>=want),"Gram lower than direct")
            worst = max(worst,float(np.max(norms[i,j]/want-1)))
    need(worst<1e-8,"Gram discrepancy")
    # Stationary formula vs equivalent direct pointwise evaluation.
    a = 7.
    bb = np.array([[.1,2.],[.35,.9]])
    tr = np.array([[-1.,.2],[-2.,5.]])
    v = np.array([[.8,3.],[.2,4.]])
    for lo,hi in [(0.,1.),(.17,.17),(.2,.93)]:
        bound = bellec(bb,tr,v,norms,a,lo,hi)
        for t in np.linspace(lo,hi,301):
            f = np.hstack([np.sqrt(1-t)*fac[0],np.sqrt(t)*fac[1]])
            op = np.linalg.norm(f.T@Q@W.T@J@W@f,2,axis=(-2,-1))**2
            b,trace,var = [(1-t)*row[0]+t*row[1] for row in (bb,tr,v)]
            direct = trace+var/(2*b)+7.5*a*np.maximum(b,op/b)
            need(np.all(direct<=bound+1e-8),"direct interior")
    for n0 in [-3.,0.,3.]:
        for nx in [-2.,0.,4.]:
            for n1 in [-1.,0.,2.]:
                for b0,b1 in [(1.,2.),(2.,1.),(1.,1.),(1.,1.+1.e-15)]:
                    t = np.linspace(.08,.91,10001)
                    y = ((1-t)**2*n0+2*(1-t)*t*nx+t*t*n1)/((1-t)*b0+t*b1)
                    upper = max_ratio((b0,b1),n0,nx,n1,.08,.91)
                    need(-1e-14<=upper-max(y)<1.e-7,"stationary grid")
    need("relief_fission.private" not in sys.modules,"generator in predictor")
    return {"ratio":float(peak/3.75),"gram_relative":worst,"rational_grids":108}


if __name__=="__main__":
    print(test())
