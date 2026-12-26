"""Deterministic identities, not extra simulated cases. Run via py312, without -O."""
import os
for key in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import sys
import math

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"04_月球数据"),str(ROOT/"05_算法代码")]

import numpy as np
from guarded_detail.operators import dual,remove,metrics,stress,factor,E,S,N
from guarded_detail import choose
from guarded_detail.segments import BASE,RATIO,LOW,HIGH
from blind_linear_risk import bank,engine,waves,predict


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-13)


def operator_checks():
    affine=np.stack((E,S,np.ones_like(S)))
    close(dual(affine),0.)
    a=np.sin(.8*E+.9*S)+np.cos(.01*S*E)
    b=np.cos(.08*S**2+.7*E)
    z=np.stack((a,b,a+b))
    q=dual(z)
    close((q*z).sum(axis=(2,3)).T,metrics(z))
    close((q[:,0]*b).sum(axis=(1,2)),(q[:,1]*a).sum(axis=(1,2)))
    close(metrics(z+affine),metrics(z))
    for L,spec in ((factor,BASE),(stress,BASE*np.sqrt(RATIO))):
        close(np.sum(L(a)*b),np.sum(a*L(b)))
        close(L(z),np.fft.ifft2(np.fft.fft2(z)*spec).real)
    for mask in LOW,HIGH:
        idx=(-np.arange(N))%N
        np.testing.assert_array_equal(mask,mask[np.ix_(idx,idx)])
    assert 8*math.exp(-7)<engine.CAL
    assert np.all(RATIO[np.any(LOW,axis=0)]>1.)
    assert np.all(RATIO[np.any(HIGH,axis=0)]<1.)
    for x in (a[:,1:],a.astype('f'),a+np.inf,a+1.e5):
        try:
            predict(x)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("operators, adjoints, masks and input checks OK")


def compression():
    w,sgn=bank.basis("anti")
    select=np.r_[np.flatnonzero(sgn>0)[:6],np.flatnonzero(sgn<0)[:8]]
    w,sgn=w[select].copy(),sgn[select].copy()
    assert set(sgn)=={-1.,1.}
    eig,sq=bank.compress(w,sgn)
    z=w.reshape(-1,N,N)
    close(remove(z),z)
    for e,L in enumerate((factor,stress)):
        for m in range(2):
            # Independent order, J W Q Sigma W^T is the transpose of M.
            mt=sgn[:,None]*L(L(dual(z)[m])).reshape(len(w),-1)@w.T
            close(eig[e,m],np.linalg.eigvalsh((mt+mt.T)*.5))
            gram=w@L(L(z)).reshape(len(w),-1).T
            q=dual(z)[m]*sgn[:,None,None]
            right=q.reshape(len(w),-1)@L(L(q)).reshape(len(w),-1).T
            close(sq[e,m],np.trace(gram@right))
    print("actual mixed-sign compression and Frobenius norms OK")


def envelope_checks():
    # A dense nonsymmetric problem, with two rectangular latent factors and indefinite H.
    n,p=9,5
    i,j=np.indices((p,n))
    w=np.sin((i+2)*(j+1)*.41)/2
    s=np.diag([1.,-1.,1.,-1.,-1.])
    h=w.T@s@w
    u=np.arange(n)
    l0=np.cos(.31*np.outer(u+1,u[:7]+2))
    l1=np.sin(.6*np.outer(u+2,u[:6]+1))*.4
    q0=np.diag((1+u)/10)
    q1=l0@l0.T/7
    x=np.cos(u)
    cost=math.log(4*2*len(bank.ACTIVE)/(.05-.01-.008))
    eig=np.zeros((2,2,p))
    sq=np.zeros((2,2,1))
    var=np.zeros_like(sq)
    for e,L in enumerate((l0,l1)):
        for m,Q in enumerate((q0,q1)):
            M=w@(L@L.T)@Q@w.T@s
            sq[e,m,0]=np.linalg.norm(L.T@Q@h@L)**2
            eig[e,m]=np.linalg.eigvalsh(.5*(M+M.T))
            var[e,m,0]=np.linalg.norm(L.T@Q@h@x)**2
    beta,pen=engine.schedule(("anti",),[eig],sq,cost)
    assert np.max(eig[:,:,-1]/beta[:,:,0])<=1./1.4+1e-14
    worst=0.
    count=0
    for lo,hi in ((0.,0.),(1.,1.),(0.,1.),(.04,.69),(.64,.98)):
        bound=engine.envelope(beta,pen,var,lo,hi)
        for t in np.linspace(lo,hi,1 if hi==lo else 1001):
            L=np.column_stack((np.sqrt(1-t)*l0,np.sqrt(t)*l1))
            for m,Q in enumerate((q0,q1)):
                b=beta[0,m,0]*(1-t)+beta[1,m,0]*t
                K=L.T@Q@h@L
                M=w@(L@L.T)@Q@w.T@s
                sign,ld=np.linalg.slogdet(np.eye(len(K))-K/b)
                assert sign==1.
                close(ld,np.linalg.slogdet(np.eye(p)-M/b)[1])
                G=np.eye(p)-.5*(M+M.T)/b
                assert np.linalg.eigvalsh(G)[0]>.28
                ldlo=np.linalg.slogdet(G)[1]
                assert ld>=ldlo-1e-13
                v=np.linalg.norm(L.T@Q@h@x)**2
                chord=(1-t)*pen[0,m,0]+t*pen[1,m,0]
                assert b*(cost-ldlo)<=chord+1.e-12
                assert chord+v/(2*b)<=bound[m,0]+1.e-12
                worst=max(worst,b*(cost-ld)+v/(2*b)-bound[m,0])
                count+=1
    assert worst<1.e-12
    print("determinant, skew, perspective, fractional enclosure:",count,"checks OK")


def phase_checks():
    assert waves.DIM==2048 and len(set(zip(waves.K,waves.J)))==waves.DIM
    assert np.all((waves.K>0)&(waves.K<=32)&(abs(waves.J)<=32)&(waves.J!=0))
    ids=np.array([0,12,203,567,1100,1513,2027,2047])
    y=np.sin(S/8.+.013*E**2)+np.cos(E/8.)
    u=waves.phi(waves.K[ids],waves.J[ids])
    f=u.reshape(-1,N*N)
    close(f@f.T,np.eye(len(f)))
    close(remove(u),u)
    z,lim=waves.limits(y,.18,.73,.008)
    close((y*u).sum(axis=(2,3)),z[ids])
    d=(u*z[ids,:,None,None]).sum(axis=1)
    v0,v1=[np.sum(L(dual(d))**2,axis=(2,3)) for L in (factor,stress)]
    direct=np.maximum(.82*v0+.18*v1,.27*v0+.73*v1)
    close(lim[:,ids],np.sqrt(2*math.log(4*2*2048/.008)*direct))
    print("FFT normalization, sign and covariance endpoints OK")


def step_check():
    a=np.cos(.4*S+.2*E)
    b=np.sin(.06*S*E)
    d=np.stack((a,b,b-a))
    scores=np.array([[.5,-.1,.01],[-.1,.5,.01]])
    step,note=choose(d,scores)
    w=np.array(note["weights"])
    assert np.count_nonzero(w)==2 and np.min(w)>=0 and w.sum()<=1.+1e-13
    close(step,np.sum(w[:,None,None]*d,axis=0))
    close(note["lb"],2*scores@w-metrics(step))
    zero,note=choose(d,-abs(scores))
    close(zero,0.)
    close(note["lb"],0.)
    print("two-direction cross terms and abstention OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    for test in (operator_checks,compression,envelope_checks,phase_checks,step_check):
        test()
