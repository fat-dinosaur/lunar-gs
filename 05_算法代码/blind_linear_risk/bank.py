"""Fixed DCT filters. No data, labels or random streams are used to construct this bank."""
from functools import lru_cache
import numpy as np
from scipy.fft import dct
from guarded_detail.operators import N, SIZE, S, E, dual, remove, factor, stress

INITIAL=("low","band","outer","outer_band","detail")
ACTIVE=INITIAL


def layout(name):
    """Indices, frequency response and fixed spatial window. Frequencies are radians/grid."""
    i,j=np.indices(SIZE)
    f,g=np.pi*i/N,np.pi*j/N
    r=np.hypot(i,j)
    def box(t):
        return np.sinc(3.5*t/np.pi)/np.sinc(.5*t/np.pi)
    gain=box(f)*box(g)
    h=-np.maximum(gain,0.)
    if name in ("band","outer_band"):
        h=h*(-np.expm1(-.5*6**2*(f*f+g*g)))
    if name=="detail":
        h=(1.-gain)*np.exp(-.5*1.1**2*(f*f+g*g))
    mask=(r>0)&(r<=26)&(np.abs(h)>1e-6)
    taper=np.clip((np.hypot(S,E)-20)/12,0.,1.) if name.startswith("outer") else np.ones(SIZE)
    return i[mask],j[mask],h[mask],taper


def basis(name):
    if name not in INITIAL:
        raise ValueError("unknown filter")
    i,j,h,win=layout(name)
    phi=dct(np.eye(N),type=2,axis=0,norm="ortho")
    z=phi[i,:,None]*phi[j,None,:]
    w=remove(z*win)*np.sqrt(np.abs(h))[:,None,None]
    return w.reshape(len(i),-1),np.sign(h)


def compress(w,signs):
    """Compress eigenproblems from 4225 latent components to the filter rank."""
    p,n=w.shape
    out=np.empty((2,2,p))
    sq=np.empty((2,2))
    for end,L in enumerate((factor,stress)):
        left=np.empty_like(w)
        for start in range(0,p,64):
            chunk=w[start:start+64].reshape(-1,*SIZE)
            left[start:start+len(chunk)]=L(chunk).reshape(len(chunk),n)
        a=left@left.T
        for m in range(2):
            right=np.empty_like(w)
            for start in range(0,p,64):
                chunk=w[start:start+64].reshape(-1,*SIZE)
                right[start:start+len(chunk)]=L(dual(chunk)[m]).reshape(len(chunk),n)
            right*=signs[:,None]
            small=left@right.T
            sq[end,m]=np.sum(a*(right@right.T))
            out[end,m]=np.linalg.eigvalsh((small+small.T)/2)
    return out,sq


@lru_cache(None)
def bank(name):
    w,signs=basis(name)
    ev,sq=compress(w,signs)
    for arr in (w,signs,ev,sq):
        arr.flags.writeable=False
    return w,signs,ev,sq


def form(y,names):
    cols=[]
    eig=[]
    fro=[]
    for name in names:
        w,signs,ev,sq=bank(name)
        cols.append(((w@y.ravel())*signs)@w)
        eig.append(ev)
        fro.append(sq)
    return np.asarray(cols).reshape(-1,*SIZE),eig,np.stack(fro,axis=-1)
