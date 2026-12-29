"""R298. Two lights, one local horizontal disparity. Pure NumPy, no I/O.

The gradient is in right-eye intensity units per native pixel. Both images
are sampled at the nominal integer alignment. d>0 maps left x to right x-d.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Reading:
    disparity: np.ndarray
    valid: np.ndarray
    edge: np.ndarray
    sd: np.ndarray | None


def read(d, ok, sd=None, radius=.75):
    ok = ok & np.isfinite(d)
    if sd is not None:
        sd = np.where(ok,sd,np.nan)
    return Reading(np.where(ok,np.clip(d,-radius,radius),0.),ok,ok & (abs(d)>=radius),sd)


def divide(x,y):
    return x/np.where(y>0,y,1.)


def center(x):
    return x-x.mean(axis=-1,keepdims=True)


def norm2(x):
    return np.sum(x*x,axis=-1)


def residualize(a,basis,reference):
    """Project batched [B,N] off [B,N,M]. Allow null nuisance directions."""
    if basis is None:
        return a
    u,s,_ = np.linalg.svd(basis,full_matrices=False)
    tol = np.maximum(s[:,0],reference)[:,None]*1e-11
    rhs = np.einsum("bik,bi->bk",u,a)*(s>tol)
    return a-np.einsum("bik,bk->bi",u,rhs)


def prepare(left,right,g,sl,sr):
    """Inputs [B,2,N]. One linearization, diagonal noise at the original addresses."""
    lc,rc = center(left),center(right)
    gain = divide((lc*rc).sum(-1), norm2(lc))
    good = (norm2(lc)>1e-24*norm2(left)) & (norm2(rc)>1e-24*norm2(right)) & (gain>0)
    variance = sr**2+gain[...,None]**2*sl**2
    if not np.all(np.isfinite(variance) & (variance>0)):
        raise ValueError("positive finite variance required")
    weight = 1/variance
    q = weight/weight.sum(-1,keepdims=True)
    col = left-(q*left).sum(-1,keepdims=True)
    denom = (q*col**2).sum(-1,keepdims=True)

    def remove(y):
        z = y-(q*y).sum(-1,keepdims=True)
        b = divide((z*q*col).sum(-1,keepdims=True),denom)
        return (z-b*col)*np.sqrt(weight)

    grad = remove(g)
    scale2 = norm2(g*np.sqrt(weight))
    ilamp = np.where(norm2(grad)>1e-22*scale2,norm2(grad),0.)
    return (remove,grad,remove(right),scale2,ilamp,variance,gain,good.all(-1))


def fit(fields,g,x,y,*,plane,free=None,calibrated=True):
    """Project photometric variables first, then common slopes and optional offsets."""
    remove,grad,r,scale2,ilamp,var,gain,good = fields
    columns = []
    if plane:
        for p in (x,y):
            columns.append(remove(g*p))
    if free=="second":
        columns.append(grad*np.array([0.,1.])[None,:,None])
    elif free=="common":
        columns.append(grad)
    elif free is not None:
        raise ValueError("free must be None, 'common' or 'second'")
    z = np.stack([c.reshape(len(g),-1) for c in columns],axis=-1) if columns else None
    ref = scale2.sum(-1)
    col = residualize(grad.reshape(len(g),-1),z,np.sqrt(ref))
    info = norm2(col)
    ok = good & (info>1e-22*ref)
    shift = divide((col*r.reshape(len(g),-1)).sum(-1),info)
    sd = divide(1.,np.sqrt(info)) if calibrated else None
    return read(shift,ok,sd), np.where(ok,info,0.)


def local_fit(left,right,gradient,sigma_left,sigma_right,*,plane=False,free=None):
    """Single patch API. Each image/gradient [2,H,W]. Positive right noise SD,
    nonnegative left SD, scalar or broadcastable. Return center only, in pixels.
    A zero reading on invalid input is a charged fallback, not a measurement.
    """
    a,b,g = [np.asarray(v,float) for v in (left,right,gradient)]
    if a.ndim!=3 or a.shape[0]!=2 or a.shape!=b.shape or g.shape!=a.shape:
        raise ValueError("three arrays [2,H,W] required")
    sl,sr = [np.broadcast_to(np.asarray(v,float),a.shape) for v in (sigma_left,sigma_right)]
    if min(a.shape[1:])<1 or not all(np.isfinite(v).all() for v in (a,b,g,sl,sr)):
        raise ValueError("empty or non-finite patch")
    if (sl<0).any() or (sr<=0).any():
        raise ValueError("invalid standard deviation")
    h,w = a.shape[1:]
    x,y = np.meshgrid(np.arange(w)-(w-1)/2,np.arange(h)-(h-1)/2)
    a,b,g,sl,sr = [v.reshape(1,2,-1) for v in (a,b,g,sl,sr)]
    fields = prepare(a,b,g,sl,sr)
    result,info = fit(fields,g,x.ravel(),y.ravel(),plane=plane,free=free)
    return dict(d_px=float(result.disparity[0]), valid=bool(result.valid[0]),
                edge=bool(result.edge[0]), info_px2_inv=float(info[0]),
                sd_px=float(result.sd[0]) if result.valid[0] else None,
                gain=fields[6][0].tolist(), lamp_info=fields[4][0].tolist())
