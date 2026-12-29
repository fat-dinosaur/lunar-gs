"""Calibrated, rank-two Gaussian surfels in a rectified camera.

The primitive has no implicit color, thickness or hidden visibility rule. A
truncated raster and a positive depth statistic are choices of the caller.
"""
from dataclasses import dataclass
import numpy as np
from .tangent import stereo_tangent

@dataclass(frozen=True)
class Surface:
    xyz: np.ndarray
    tangent: np.ndarray
    covariance: np.ndarray
    normal: np.ndarray

def _real(a):
    if np.iscomplexobj(a):
        raise ValueError('real coordinates required')
    a=np.asarray(a,dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite coordinates')
    return a

def _parameters(d,g,P):
    d,g,P=map(_real,(d,g,P))
    if np.any(d<=0) or g.shape[-1:]!=(2,) or P.shape[-2:]!=(2,2):
        raise ValueError('positive disparity, gradient (2,), precision (2,2)')
    if not np.allclose(P[...,1,0],P[...,0,1],rtol=1.e-12,atol=0.):
        raise ValueError('symmetric precision required')
    p=P[...,0,0]
    q=P[...,0,1]
    t=P[...,1,1]
    with np.errstate(invalid='raise',over='raise'):
        det=p*t-q*q
    if np.any(p<=0) or np.any(det<=0):
        raise ValueError('positive definite precision required')
    shape=np.broadcast_shapes(d.shape,g.shape[:-1],P.shape[:-2])
    return (np.broadcast_to(d,shape),np.broadcast_to(g,shape+(2,)),
            np.broadcast_to(P,shape+(2,2)),det)

def lift(uv,disparity,gradient,precision,*,fx,fy,cx,cy,baseline):
    """Lift an image ellipse to a 3-D tangent Gaussian.

    Positions are (column,row) in pixels; disparity is u_left - u_right in
    pixels. Its two derivatives are per pixel. Precision is the inverse of
    the desired LEFT differential covariance in inverse square pixels.
    Baseline in metres. Normals point toward increasing ray coordinate.
    """
    d,g,P,det=_parameters(disparity,gradient,precision)
    if not np.isscalar(baseline) or not np.isfinite(baseline) or baseline<=0:
        raise ValueError('positive baseline required')
    z=fx*baseline/d
    result=stereo_tangent(uv,z,-(z/d)[...,None]*g,fx=fx,fy=fy,cx=cx,cy=cy,
                          baseline=baseline,sigma_px=1.)
    T=result.tangents
    inv=P[...,::-1,::-1].copy()
    inv[...,1,0]=inv[...,0,1]=-P[...,0,1]
    inv/=det[...,None,None]
    cov=(T@inv)@T.swapaxes(-2,-1)
    n=np.cross(T[...,0],T[...,1])
    n/=np.linalg.norm(n,axis=-1,keepdims=True)
    if not np.isfinite(cov).all() or not np.isfinite(n).all():
        raise ArithmeticError('invalid lifted surface')
    return Surface(result.xyz,T,cov,n)

def intersect(offset,disparity,gradient,precision):
    """Return exact on-plane disparity and unnormalized intrinsic kernel.

    offset is query minus center (column,row) in pixels. The kernel is the
    value at the 3-D ray/plane intersection, normalized to unity at the mean.
    An intersection on or behind the depth pole is an error, never a sample.
    """
    d,g,P,_=_parameters(disparity,gradient,precision)
    x=_real(offset)
    if x.shape[-1:]!=(2,):
        raise ValueError('pixel offset pair required')
    dp=d+(x*g).sum(axis=-1)
    if np.any(dp<=0):
        raise ValueError('query outside positive half-space')
    quadratic=(P[...,0,0]*x[...,0]**2+2*P[...,0,1]*x[...,0]*x[...,1]+
               P[...,1,1]*x[...,1]**2)
    kernel=np.exp(-.5*quadratic*(d/dp)**2)
    return dp,kernel
