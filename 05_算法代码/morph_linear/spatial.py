"""Fixed, affine-annihilating, spatially local linear contrasts."""
from functools import lru_cache
import numpy as np
from scipy.fft import dct
from guarded_detail.operators import E,S,SIZE,N,remove
from blind_linear_risk import bank

LOCAL=("disc","lap","col","wide")
EDGE=("x4","b4","x6")
LOW=("drift","shelter")


def gentle(name):
    k,j=np.indices(SIZE)
    mask=(k*k+j*j>0)&(k*k+j*j<=12**2)
    phi=dct(np.eye(N),type=2,axis=0,norm="ortho")
    z=phi[k[mask],:,None]*phi[j[mask],None,:]
    if name=="shelter":
        z=z*np.clip((np.hypot(E,S)-16.)/18.,0.,1.)
    return remove(z)


@lru_cache(None)
def material(name):
    if name not in LOCAL+LOW+EDGE:
        return bank.bank(name)
    radius=21. if name in ("wide","col","x4","b4") else 15.
    i,j=np.where(np.hypot(E,S)<=radius)
    rows=np.arange(len(i))
    z=np.zeros((len(i),*SIZE))
    z[rows,i,j]=1.
    if name in LOW:
        z=gentle(name)
    elif name in EDGE:
        z.fill(0.)
        kernel=np.array([1.,-4.,6.,-4.,1.])/16.
        if name=="x6":
            kernel=np.convolve(kernel,[-.25,.5,-.25])
        for j0,value in enumerate(kernel):
            z[rows,i,j+j0-len(kernel)//2]=value
        if name=="b4":
            for i0,value in enumerate(kernel):
                z[rows,i+i0-len(kernel)//2,j]+=value
            z*=.5
    elif name=="disc":
        for a in range(-3,4):
            for b in range(-3,4):
                z[rows,i+a,j+b]-=1./49
    elif name in ("lap","wide"):
        for a,b in [(0,1),(0,-1),(1,0),(-1,0)]:
            z[rows,i+a,j+b]-=.25
    elif name=="col":
        z[rows,i,j-1]-=.5
        z[rows,i,j+1]-=.5
    w=z.reshape(len(z),N*N)
    sign=np.full(len(z),-1. if name in LOW else 1.)
    ev,sq=bank.compress(w,sign)
    for item in (w,sign,ev,sq):
        item.flags.writeable=False
    return w,sign,ev,sq


def build(y,names):
    direction=[]
    for name in names:
        w,sign,_,_=material(name)
        direction.append(((w@y.ravel())*sign)@w)
    return np.asarray(direction).reshape(-1,*SIZE)
