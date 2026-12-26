"""Pre-calibration of E028 bounds. No scene enters the matrix calculations."""
from functools import lru_cache
import math
import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import chi2
from blind_linear_risk import bank, engine
from guarded_detail.operators import factor, stress, dual, need, SIZE


def grams(w, signs, op):
    """A=WL, C=JWQL. Form AA' and CC' for the two losses."""
    n = len(w)
    left = np.empty_like(w)
    right = np.empty((2,*w.shape))
    for start in range(0,n,32):
        sl = slice(start,start+32)
        maps = w[sl].reshape(-1,*SIZE)
        left[sl] = op(maps).reshape(-1,w.shape[1])
        right[:,sl] = op(dual(maps)).reshape(2,-1,w.shape[1])*signs[None,sl,None]
    return left@left.T, right@right.swapaxes(-1,-2)


def block_bounds(left,right):
    """Upper squares for ||C_i' A_j||_op. Ridge protects singular Grams."""
    n = left.shape[-1]
    def inflate(x):
        return (x+x.T)*.5 + np.eye(n)*(max(1.e-32,np.trace(x))*1.e-13)
    root = [np.linalg.cholesky(inflate(a)) for a in left]
    limits = np.zeros((2,2,2))
    for i in range(2):
        for m,c in enumerate(right[i]):
            c = inflate(c)
            for j,R in enumerate(root):
                mat = R.T@c@R
                top = eigvalsh((mat+mat.T)*.5,subset_by_index=[n-1,n-1],
                               check_finite=False)[0]
                limits[i,j,m] = top*(1+1e-11)
    need(np.isfinite(limits).all() and np.min(limits)>0,"block norm")
    return limits


@lru_cache(1)
def dictionary():
    norms,eigs,fro,rank = [],[],[],[]
    for name in bank.ACTIVE:
        w,s,spec,sq = bank.bank(name)
        left,right = (np.stack(q) for q in zip(*(grams(w,s,L) for L in (factor,stress))))
        norms.append(block_bounds(left,right))
        diag = np.einsum("eij,emij->em",left,right)
        need(np.allclose(diag,sq,atol=1e-16,rtol=1e-10),"Gram order")
        eigs.append(spec)
        fro.append(sq)
        rank.append(len(w))
        del left,right
    return np.stack(norms,axis=-1),eigs,np.stack(fro,axis=-1),np.array(rank)


def max_ratio(beta,n0,nx,n1,lo=0.,hi=1.):
    """Maximize a quadratic in Bernstein form divided by a positive line.

    The derivative numerator is monotone since its derivative is N'' times b.
    For an interior maximum solve in u=t/(1-t) using the stable positive root.
    Works with simultaneous broadcasted left/right endpoint arrays.
    """
    b0,b1 = beta
    def f(t):
        u = 1.-t
        return (u*u*n0+2*u*t*nx+t*t*n1)/(u*b0+t*b1)
    d0 = 2*b0*nx-(b0+b1)*n0
    d1 = (b0+b1)*n1-2*b1*nx
    dm = b0*n1-b1*n0
    ok = (d0>0)&(d1<0)
    rad = np.sqrt(np.maximum(0.,dm*dm-d0*d1))
    num = np.where(dm>=0,rad+dm,d0)
    den = np.where(dm>=0,-d1,rad-dm)
    t = np.where(ok,num/np.where(ok,num+den,1.),lo)
    return np.maximum(np.maximum(f(lo),f(hi)),f(np.clip(t,lo,hi)))


def product(a,b):
    return np.stack([a[0]*b[0], (a[0]*b[1]+a[1]*b[0])*.5, a[1]*b[1]])


def bellec(beta,tr,v,blocks,a,lo,hi):
    norm2 = np.stack([blocks[0,0],(blocks[0,1]+blocks[1,0])*.5,blocks[1,1]])
    base = product(tr,beta) + .5*product(v,np.ones_like(beta))
    def one(q):
        return max_ratio(beta,*(base+7.5*a*q),lo,hi)
    return np.maximum(one(product(beta,beta)),one(norm2))


# R111 SHARED.md. Conditional real-arithmetic bounds. On a failed premise use 1.
CASES = {"low":(360,30,7,True,.25), "anti":(749,23,7,True,.4),
         "ring":(749,20,7,True,.4), "hybrid":(999,25,7,True,.4),
         "boost":(776,34,9,False,.25), "detail":(556,30,4,False,.25),
         "east_boost":(693,30,17,False,.25)}


def factors(beta,tr,fro,rank):
    k = fro/beta**2
    cross = np.minimum(3.314*k[0]*beta[0]/beta[1],k[1]*beta[1]/(.132*beta[0]))
    B = np.maximum(k.max(axis=0),cross)
    out = np.ones_like(B)
    for j,name in enumerate(bank.ACTIVE):
        r,l,u,neg,c = CASES[name]
        T = tr[:,:,j]/beta[:,:,j]
        ell = -T.max(axis=0) if neg else T.min(axis=0)-B[:,j]/2
        good = (rank[j]<=r)&(ell>=l)&(B[:,j]<=u)
        out[good,j] = c
    return out


@lru_cache(2)
def calibration(screen):
    blocks,eigs,fro,rank = dictionary()
    delta = .05-(.01 if screen else 0.)-.008
    a = math.log(56/delta)
    beta,p = engine.schedule(bank.ACTIVE,eigs,fro,a)
    tr = np.stack([ev.sum(axis=-1) for ev in eigs],axis=-1)
    op = np.sqrt(np.stack([blocks[0,0],blocks[1,1]]))
    bb = np.maximum(np.maximum(1e-12,op),np.sqrt(fro/(15*a)))
    c = factors(beta,tr,fro,rank)
    rad = np.sqrt(chi2.isf(delta/56,np.r_[4225,rank]))
    return a,beta,p,tr,bb,c,rad


@lru_cache(64)
def nodes(screen,lo,hi):
    """Sorted spectrum bound, endpoints of 64 subintervals, before seeing v."""
    a,beta = calibration(screen)[:2]
    t = np.linspace(lo,hi,65)[:,None,None]
    b = engine.line(beta,t)
    p = np.empty_like(b)
    for j,e in enumerate(dictionary()[1]):
        grid = engine.line(e,t)
        p[:,:,j] = b[:,:,j]*(a-np.log1p(-grid/b[:,:,j,None]).sum(axis=-1))
    return t,b,p


def aligned(b,p,v):
    x,y,w = (np.stack([u[:-1],u[1:]]) for u in (b,p,v))
    n = product(x,y)+.5*product(w,np.ones_like(w))
    return max_ratio(x,*n).max(axis=0)


METHODS = ("det","bellec","bellec_same","ball","projection","aligned","tilted")


def margins(v,screen,lo,hi):
    need(0<=lo<=hi<=1 and v.shape==(2,2,7) and np.isfinite(v).all() and
         np.min(v)>=0,"variance or parameter range")
    a,beta,p,tr,bb,c,r = calibration(screen)
    blocks = dictionary()[0]
    t,b,pt = nodes(screen,lo,hi)
    vt = engine.line(v,t)
    sd = np.sqrt(np.maximum(vt[0],vt[-1]))
    out = dict(det=engine.envelope(beta,p,v,lo,hi),
               bellec=bellec(bb,tr,v,blocks,a,lo,hi),
               bellec_same=bellec(beta,tr,v,blocks,a,lo,hi),
               ball=r[0]*sd,projection=r[1:]*sd,
               aligned=aligned(b,pt,vt),tilted=aligned(b,pt+b*np.log(c),vt))
    need(tuple(out)==METHODS and np.isfinite(list(out.values())).all(),"margin")
    need(np.all(out["aligned"]<=out["det"]+1e-10) and
         np.all(out["tilted"]<=out["aligned"]+1e-10),"ordering")
    return out
