"""Development-only replay and matrix checks. No file or formal seed access."""
from hashlib import sha256
import hmac
import json
from math import sqrt
import platform
import sys

import numpy as np
from . import factor, generate

DEV = bytes(range(32))
EXPECTED = (
    "ccbf072374cec236a0207d2a22bf040a451cfeec1949fa327e3c20fb7821e507",
    "258ad1ae1eaf89dbc234892534e1d6cbec18c0c6583c9ee2634f53eb9c344745",
    "52dfdd17e80d70717b6daaa8d86a5950e1eb288eb36291cb887f080ae9456106",
    "b3c97e27038ff7e280e2bfdba509e14af75d552b94567d9f21f4f8b3ee8eadfb",
)
FAMILIES = ("smooth","crater","rim","rough")
REGIMES = ("nominal","stress")
FIELDS = ("x","y","zeta")
I = np.arange(65)
DIST = np.abs(I[:,None]-I)
DIST = np.minimum(DIST,65-DIST)
K = np.array([16.,6.,1.,0.])[np.minimum(DIST,3)]
K2 = K@K
SOUTH,EAST = np.meshgrid((I-32)*1.5,(I-32)*1.5,indexing="ij")


def need(ok, msg):
    if not ok:
        raise AssertionError(msg)


def close(actual, expected, tol=2e-13):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=tol)


def fails(fn, *args):
    try:
        fn(*args)
    except (TypeError, ValueError):
        return
    raise AssertionError("invalid input accepted")


def matrices():
    # Explicit circulants. No FFT, roll or stochastic diagonal estimate.
    need(np.array_equal(K,K.T),"asymmetry")
    close(K2, np.array([330,204,68,12,1,0])[np.minimum(DIST,5)], 0.)
    close(np.diag(K2@K2),201670.,0.)
    t = 2*np.pi*I/65
    eigen = 14+12*np.cos(t)+4*np.cos(t)**2
    close(np.linalg.eigvalsh(K),np.sort(eigen))
    need(eigen.min()>=6, "nonpositive eigenvalue")
    peak = var_err = 0.
    for start in range(0,65**2,32):
        indices = np.arange(start,min(65**2,start+32))
        r,c = divmod(indices,65)
        basis = np.zeros((len(r),65,65))
        basis[np.arange(len(r)),r,c] = 1.
        actual = factor(basis)
        expected = .65*(K[r,:,None]*K[c,None,:])/330.
        peak = max(peak,float(np.abs(actual-expected).max()))
        var_err = max(var_err,float(np.abs(np.sum(actual**2,axis=(1,2))-.65**2).max()))
    need(peak<1e-15 and var_err<1e-15,"basis or variance")
    z = np.sin(np.arange(6*65**2,dtype=float)).reshape(2,3,65,65)[:,:,:,::-1]
    z.setflags(write=False)
    q = np.cos(1.7*z)
    f = factor(z)
    close(f,.65/330*(K@z@K))
    close(factor(2*z-q),2*f-factor(q))
    close(np.sum(q*f,axis=(-2,-1)),np.sum(factor(q)*z,axis=(-2,-1)),2e-11)
    need(f.dtype.str=="<f8" and f.flags.c_contiguous and not np.shares_memory(z,f),"copy")
    close(factor(z.astype(">f8")),f,0.)
    need(factor(z[:0]).shape==(0,3,65,65),"empty batch")
    for bad in (np.zeros((65,)),np.zeros((65,64)),z.astype("f4"),z.astype(complex),np.full((65,65),np.nan)):
        fails(factor,bad)
    impulse = np.zeros((65,65))
    impulse[0,0] = 1.
    covariance = factor(factor(impulse))
    close(covariance, (.65/330)**2*K2[:,0,None]*K2[None,:,0])
    need(covariance[0,-1]>0 and not np.isclose(np.linalg.norm(covariance),.65),"not white; L != LL^T")
    return dict(basis=65**2,max_entry_error=peak,max_variance_error=var_err,
                spectrum=[.65*float(f(eigen))**2/330 for f in (min,max)],
                wrong_two_pass_sd=float(np.linalg.norm(covariance)),
                corr_east=float(covariance[0,-1]/covariance[0,0]),
                stress_corr_east=float((K2@K2)[0,1]/201670))


def _digest(rows):
    return sha256(b"".join(r[k].tobytes(order="C") for r in rows for k in FIELDS)).hexdigest()


def _reconstruct(g,family,seen):
    def source(purpose):
        tag = b"E025/relief_fission/v1/"+g.to_bytes(8,"big")+b"/"+family.encode("ascii")+b"/"+purpose.encode("ascii")
        seed = hmac.new(DEV,tag,sha256).hexdigest()
        need(seed not in seen,"domain reused")
        seen.add(seed)
        return np.random.Generator(np.random.PCG64(int(seed,16)))
    source("terrain")  # The terrain bytes are covered by the pinned digest.
    coeff = source("plane").random(3)
    plane = 10*coeff[0]-5+(.2*coeff[1]-.1)*EAST+(.2*coeff[2]-.1)*SOUTH
    xi = source("xi").standard_normal((65,65))
    zeta = source("zeta").standard_normal((65,65))
    nominal = (.65/330)*(K@xi@K)
    stress = (.975/sqrt(330*201670))*(K@xi@K2)
    return plane, xi, zeta, nominal, stress


def detrend(x):
    y = x-x.mean()
    for a in (EAST,SOUTH):
        y = y-a*((x*a).sum()/(a*a).sum())
    return y


def algebra(x,plane,y,zeta):
    # Deliberately reuse y and V in the baseline and weights. No scoring or fitting.
    tau = 1.25
    t,v = y+tau*factor(zeta),y-factor(zeta)/tau
    directions = np.stack((t, np.roll(t,1,axis=0)-t))
    b = y+.2*np.sin(y)
    weights = .25*(1+np.tanh([v[32,32],y[31,32]]))
    delta = np.tensordot(weights,directions,axes=(0,0))
    def diff(z):
        return np.diff(detrend(z),axis=1)
    largest = 0.
    for A in (detrend,diff):
        close(A(plane),0.)
        def gain(z):
            return float(np.sum(A(z-b)**2)-np.sum(A(z-b-delta)**2))
        predicted = 2*sum(a*np.sum(A(d)*A(v-x-plane)) for a,d in zip(weights,directions,strict=True))
        largest = max(largest,abs(gain(v)-gain(x)-predicted))
    need(largest<1e-9,"failure of baseline cancellation")
    return largest


def paired():
    for bad in (-1,4,True,2.):
        fails(generate,DEV,bad)
    fails(generate,DEV[:31],0)
    fails(generate,bytearray(DEV),0)
    state = np.random.get_state()
    accum = {k:[] for k in ("xi","zeta","nominal","stress")}
    variation = {k:[] for k in FAMILIES}
    seen,algebra_error,model_error = set(),0.,0.
    for g in range(4):
        rows = generate(DEV,g)
        need(type(rows) is list and len(rows)==8,"group length")
        arrays = []
        for r in rows:
            need(type(r) is dict and set(r)=={"family","regime",*FIELDS},"schema")
            for k in FIELDS:
                x = r[k]
                need(x.shape==(65,65) and x.dtype.str=="<f8" and x.flags.c_contiguous and
                     np.isfinite(x).all() and not any(np.shares_memory(x,v) for v in arrays),"array")
                arrays.append(x)
        need(_digest(rows)==EXPECTED[g],"development replay changed")
        for j,family in enumerate(FAMILIES):
            pair = rows[2*j:2*j+2]
            need([(r["family"],r["regime"]) for r in pair]==[(family,k) for k in REGIMES],"order")
            plane,xi,zeta,n,s = _reconstruct(g,family,seen)
            x = pair[0]["x"]
            variation[family].append(float(detrend(x).std()))
            for k,q in zip(accum,(xi,zeta,n,s),strict=True):
                accum[k].append(q)
            for r,err in zip(pair,(n,s),strict=True):
                close(r["x"],x,0.)
                close(r["zeta"],zeta,0.)
                model_error = max(model_error,float(np.max(np.abs(r["y"]-x-plane-err))))
            close(pair[1]["y"]-pair[0]["y"],s-n)
            algebra_error = max(algebra_error,algebra(x,plane,pair[0]["y"],zeta))
        rows[0]["x"][0,0] += 1.
        need(_digest(generate(DEV,g))==EXPECTED[g],"state leaked across draws")
    need(model_error<1e-13 and len(seen)==64,"wrong paired response")
    current = np.random.get_state()
    need(state[0]==current[0] and np.array_equal(state[1],current[1]) and state[2:]==current[2:],
         "global RNG changed")
    data = {k:np.ravel(a) for k,a in accum.items()}
    return dict(domains=len(seen),replay=list(EXPECTED),max_model_error_m=model_error,
                max_cancellation_error=algebra_error,
                std={k:float(x.std()) for k,x in data.items()},
                white_sample_corr=float(np.corrcoef(data["xi"],data["zeta"])[0,1]),
                detrended_sd_m={k:[min(v),max(v)] for k,v in variation.items()})


def fission():
    # q kills constants and either slope. Compare fixed linear forms of T and V.
    q = np.zeros((65,65))
    q[31:34,32] = [1.,-2.,1.]
    for col in (np.ones_like(q),EAST,SOUTH):
        need((q*col).sum()==0.,"plane survived")
    a = factor(q)
    b = .975/sqrt(330*201670)*(K@q@K2)
    a2,b2,cross = (float((i*j).sum()) for i,j in ((a,a),(b,b),(a,b)))
    close(b2/a2,2.25)
    for tau in (.5,1.,1.25,2.):
        close((a*a).sum()+((tau*a)*(-a/tau)).sum(),0.)
        close((b*b).sum()+((tau*a)*(-a/tau)).sum(),1.25*a2)
    need(abs(cross-a2)>1e-3,"duplicate-regime leak not detected")
    return dict(tau=1.,nominal_cov=0.,stress_cov=b2-a2,stress_V_variance_ratio=(b2+a2)/(2*a2),
                stress_T_nominal_V_cov=cross-a2,nominal_contrast_variance=a2)


if __name__=="__main__":
    need("relief_fission.private" not in sys.modules,"private imported by public operator")
    matrix = matrices()
    print(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
                          factor=matrix,paired=paired(),contrast=fission()),indent=2,allow_nan=False))
