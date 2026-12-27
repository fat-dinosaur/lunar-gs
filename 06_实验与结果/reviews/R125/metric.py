"""Exact Gram of the ideal R105 map acting on supplied binary64 grids."""
from fractions import Fraction as Q
from math import lcm
from functools import lru_cache
import numpy as np

N=65


@lru_cache(None)
def factors():
    # Assemble the rational projections from integer coverage weights.
    cover=[min(i+1,N-i,5) for i in range(N)]
    C=np.full((N,N),Q(0),dtype=object)
    U=C.copy()
    for lo in range(N-4):
        q=[60//cover[lo+i] for i in range(5)]
        s=sum(q)
        t=sum(i*v for i,v in enumerate(q))
        det=s*sum(i*i*v for i,v in enumerate(q))-t*t
        assert det>0
        for i in range(5):
            for j in range(5):
                c=Q(q[i]*q[j],60*s)
                C[lo+i,lo+j]+=c
                U[lo+i,lo+j]+=c*Q((s*i-t)*(s*j-t),det)
    M=lcm(*(x.denominator for a in (C,U) for x in a.flat))
    P,R=(np.array([int(x*M) for x in a.flat],object).reshape(N,N) for a in (C,U))
    for a in (P,R):
        assert np.array_equal(a,a.T)
        a.flags.writeable=False
    assert np.all(P.sum(axis=1)==M) and np.all(R.sum(axis=1)==0)
    assert np.array_equal((P+R)@np.arange(N,dtype=object),np.arange(N,dtype=object)*M)
    return M,P,R


def left(P,z):
    # Use only the nine nonzero diagonals. All products use Python integers.
    acc=np.zeros_like(z,dtype=object)
    for k in range(-4,5):
        i=max(0,-k)
        j=min(N,N-k)
        acc[:,i:j,:]+=P.diagonal(k)[None,:,None]*z[:,i+k:j+k,:]
    return acc


def right(z,P):
    return left(P,z.transpose(0,2,1)).transpose(0,2,1)


def exact(z):
    assert z.shape[1:]==(N,N) and z.dtype==np.float64 and np.isfinite(z).all()
    pairs=[float(v).as_integer_ratio() for v in z.flat]
    den=max(d for n,d in pairs)
    Z=np.array([n*(den//d) for n,d in pairs],object).reshape(z.shape)
    M,P,R=factors()
    F=Z*(M*M)-right(left(P+R,Z),P)-right(left(P,Z),R)
    g=Z.reshape(len(z),-1)@F.reshape(len(z),-1).T
    assert np.array_equal(g,g.T) and all(type(v) is int for v in g.flat)
    return dict(denominator=(N*M*den)**2,entries=g.tolist())


def floats(obj):
    return np.array([[v/obj["denominator"] for v in row] for row in obj["entries"]])
