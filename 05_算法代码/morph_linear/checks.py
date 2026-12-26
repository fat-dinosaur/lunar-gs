"""Numerical identities. Shape examples, where needed, only from development group zero."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from development import rf,detail,inner,gram,np
from guarded_detail.operators import E,S,N,PIXELS,factor,stress,remove
from morph_linear import contrasts,energy
from morph_linear.spatial import material
from morph_linear.screen import HIGH,CHEAP,RATIO,interval
from blind_linear_risk.waves import K,J,phi


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=2.e-13)


def test_operator(y,x):
    close(gram(np.stack((E,S,np.ones_like(S)))),0.)
    close(inner(x,gram(y)),inner(y,gram(x)))
    a,b,c,r=detail(x,y)
    close([a*a,a*b,b*b+c*c,r*r],
          [inner(x,gram(x)),inner(x,gram(y)),inner(y,gram(y)),inner(y-x,gram(y-x))])
    # Validate the diagonal formula at every Fourier frequency in blocks.
    f=np.fft.fft(np.eye(N),norm="ortho")
    for j in range(N):
        response=f[:,None,:]*f[j,None,:,None]
        close(np.sum(response.conj()*gram(response),axis=(1,2)),energy.DIAG[j])
    for mask in (HIGH,CHEAP):
        idx=(-np.arange(N))%N
        np.testing.assert_array_equal(mask,mask[np.ix_(idx,idx)])
    assert np.all(RATIO[HIGH.any(axis=0)]<1) and np.all(RATIO[CHEAP.any(axis=0)]>1)
    print("R105, adjoint, affine annihilation, 4225 Fourier diagonals and both masks OK")


def directions():
    for name in contrasts.ACTIVE:
        w,sgn,_,_=material(name)
        basis=np.stack((S,E,np.ones_like(E))).reshape(3,-1).T
        raw=w@basis
        scaled=w@(basis/np.linalg.norm(basis,axis=0))
        print(name,"affine residual (raw and unit axes)",abs(raw).max(),abs(scaled).max())
        close(scaled,0.)
        # Check the third Gram operator in an order distinct from that of summary().
        z=w.reshape(-1,N,N)
        for k,L in enumerate((factor,stress)):
            q=L(L(gram(z))).reshape(len(w),-1)
            mt=(sgn[:,None]*q)@w.T
            spec,fro=contrasts.summary(name)
            close(spec[k,2],np.linalg.eigvalsh((mt+mt.T)/2))
            gram0=w@L(L(z)).reshape(len(w),-1).T
            gram1=(sgn[:,None]*q)@(sgn[:,None]*gram(z).reshape(len(w),-1)).T
            close(fro[k,2],np.sum(gram0*gram1))
    ids=np.array([0,128,430,866,1600,2047])
    raw=phi(K[ids],J[ids])
    z=np.linspace(-2.,1.,12).reshape(6,2)
    d=np.einsum("iv,ivab->iab",z,raw)
    for k,L in enumerate((factor,stress)):
        v=contrasts.phase_cov()[k,2,ids]
        close(np.einsum("iv,ivw,iw->i",z,v,z),(L(gram(d))**2).sum(axis=(-2,-1)))
    print("fixed filters, signed spectra, Frobenius and compact Fourier variances OK")


def test_energy(y):
    lo,hi=interval(y)
    for lo,hi in ((lo,hi),(0.,1.),(0.,0.),(1.,1.)):
        lower=energy.lower(y,lo,hi)
        for t in np.linspace(lo,hi,13):
            # Independent residual check by CG on I + 2 s sqrt(Sigma) W sqrt(Sigma).
            from scipy.sparse.linalg import LinearOperator,cg
            power=energy.SIG0+t*energy.DIFF
            s=energy.LEVEL
            def L(v):
                return np.fft.ifft2(np.sqrt(power)*np.fft.fft2(v.reshape(N,N))).real
            def fn(u):
                return u+2*s*L(gram(L(u))).ravel()
            z=remove(y)
            q=gram(z)
            v=L(q).ravel()
            u,code=cg(LinearOperator((PIXELS,PIXELS),matvec=fn,dtype=float),v,rtol=1.e-12)
            assert code==0
            exact_quadratic=inner(q,z)-2*s*(v@u)
            penalty=(np.log1p(2*s*power*energy.DIAG).sum()/2+np.log(4./energy.COST))/s
            assert lower<=exact_quadratic-penalty+1.e-12
    print("52 CG checks of the full energy variational bound and continuous enclosure OK")


def test_small():
    # Whitened covariance in its eigenbasis. Gaussian MGF from direct completion of squares.
    for sigma in (0.,.01,.3,1.,4.):
        for s in (.1,1.,300.):
            d=1.+2*s*sigma
            a=s/d
            prec=1-2*a*sigma
            assert prec>0.
            close(-.5*np.log(prec)-.5*np.log(d),0.)
            close(a+2*a*a*sigma/prec,s)
    # Algebraic edge cases around the overshoot boundary.
    for u in (-3.,0.,.5,1.,2.):
        for jump in (0.,.25,.5,1.,2.,4.):
            gap=1.-u-.5*jump
            actual=abs(1.-u)-abs(1.-u-jump)
            close(actual,min(jump,2*gap) if gap>=0. else -min(jump,-2*gap))
            if jump>0 and gap>0:
                assert actual>0
    print("Gaussian transform, exact boundary, zero step and overshoot counterexample OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    case=rf.generate(bytes(range(32)),0)[-1]
    test_small()
    test_operator(case["y"],case["x"])
    test_energy(case["y"])
    directions()
