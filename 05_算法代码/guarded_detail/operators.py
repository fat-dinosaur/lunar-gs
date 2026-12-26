"""The two losses and all image operators. The generation module is not a dependency."""
from functools import lru_cache
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import uniform_filter

from paired_innovation import _plane
from relief_fission.public import factor

N = 65
D = 4
SIZE = (N,N)
PIXELS = N*N
EDGES = 2*(N-2)*(N-2-D)
T = (np.arange(N,dtype=float)-N//2)*1.5
S, E = np.meshgrid(T,T,indexing="ij")
J = np.stack((np.ones(SIZE)/N,E/np.linalg.norm(E),S/np.linalg.norm(S))).reshape(3,-1)
VALID = np.ones(SIZE,bool)
AXES = (-2,-1)


def need(b, reason):
    if not b:
        raise ValueError(reason)


def check(z):
    need(type(z) is np.ndarray and z.shape==SIZE and z.dtype==np.dtype("<f8") and
         np.isfinite(z).all() and np.max(abs(z))<1e4,"input shape, precision or range")


def remove(z):
    a=z.reshape(-1,PIXELS)
    return (a-(a @ J.T) @ J).reshape(z.shape)


def read(z):
    """Forward C followed by D. No reflection, filling or partial discs."""
    base=uniform_filter(z,size=3,axes=AXES,mode="constant")[...,1:-1,1:-1]
    return base[...,D:,:]-base[...,:-D,:],base[...,D:]-base[...,:-D]


def transpose(v,h):
    """Transpose D then transpose the restricted 3 by 3 disc means."""
    p=np.zeros((*v.shape[:-2],N,N))
    r=p[...,1:-1,1:-1]
    r[...,D:,:]+=v
    r[...,:-D,:]-=v
    r[...,D:]+=h
    r[...,:-D]-=h
    return uniform_filter(p,size=3,axes=AXES,mode="constant")


def metrics(z):
    """Forward losses for a stack of estimation errors. Both units are m^2."""
    p=remove(z)
    v,h=read(p)
    return np.stack(((p*p).mean(axis=AXES),
                     ((v*v).sum(axis=AXES)+(h*h).sum(axis=AXES))/EDGES),axis=-1)


def dual(z):
    """Return Q_0 z and Q_1 z, not their square roots."""
    p=remove(z)
    return np.stack((p/PIXELS,remove(transpose(*read(p)))/EDGES))


def base(z):
    level=_plane(z,VALID,E,S)
    need(level[1].all(),"ill-conditioned robust fit")
    return level[0]


def blur_columns(a):
    return 16*a+6*(np.roll(a,1,axis=-1)+np.roll(a,-1,axis=-1))+(
       np.roll(a,2,axis=-1)+np.roll(a,-2,axis=-1))


def stress(a):
    """L_1. Rearrange the known factor so a latent whitening solve is unnecessary."""
    return (1.5*np.sqrt(330./201670))*blur_columns(factor(a))


def other(a):
    """L_0^{-1} Sigma_1 for perturbations and adjoints."""
    z=blur_columns(blur_columns(factor(a)))
    return ((1.5**2)*330/201670)*z


@lru_cache(None)
def kernel(sigma,kind):
    """Long-grid symmetric kernels with equal second moment, affine boundary correction."""
    u=(T[None,:]-T[:,None])/1.5
    if kind=="gauss":
        k=np.exp(-.5*(u/sigma)**2)
    elif kind=="tent":
        # Fit the tent radius on an unrestricted integer line.
        x=np.arange(-64.,65.)
        g=np.exp(-.5*(x/sigma)**2)
        target=g@(x*x)/g.sum()
        lo,hi=1.,64.
        for _ in range(55):
            m=(lo+hi)*.5
            w=np.maximum(m-abs(x),0.)
            if (w@(x*x))/w.sum()<target:
                lo=m
            else:
                hi=m
        k=np.maximum(hi-abs(u),0.)
    else:
        raise ValueError("kernel family")
    s=k.sum(axis=1)
    t=(k*u).sum(axis=1)
    v=(k*u*u).sum(axis=1)
    c=s*v-t*t
    need(np.min(c)>0,"rank of local linear fit")
    a=k*(v[:,None]-t[:,None]*u)/c[:,None]
    need(np.max(abs(a.sum(1)-1))<1.e-12 and np.max(abs((a*u).sum(1)))<1.e-12,
         "affine reproduction")
    a.flags.writeable=False
    return a


def smooth(v,scale,kind):
    mat=kernel(scale,kind)
    return (mat@v)@mat.T


@lru_cache(None)
def noise():
    """Known nominal covariance diagonal in a real orthogonal cosine basis."""
    e=dctn(np.eye(N),axes=(0,),norm="ortho")
    d=np.arange(N)
    lag=abs(d[:,None]-d[None,:])
    cor=np.zeros(N)
    cor[:5]=np.array([330,204,68,12,1])/330
    g=np.diag((e@cor[np.minimum(lag,N-lag)])@e.T)
    return (.65**2)*np.outer(g,g)


def wiener(y):
    """Strong adaptive comparator. Pool the adjacent DCT powers in dyadic rings."""
    r=remove(y)
    z=dctn(r,norm="ortho")
    i,j=np.indices(SIZE)
    f=np.sqrt(i*i+j*j)
    ans=np.zeros_like(z)
    var=noise()
    for lo,hi in zip((1,3,5,8,12,18,27,40,60),(3,5,8,12,18,27,40,60,100)):
        ok=(f>=lo)&(f<hi)
        a=max(0.,np.mean(z[ok]**2-var[ok]))
        ans[ok]=z[ok]*a/(a+var[ok])
    return y-r+idctn(ans,norm="ortho")
