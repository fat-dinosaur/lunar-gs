"""Pointwise squared-regret limits in physical depth, conditional on an interval.

These operators take intervals, never reference measurements. They do not certify
that a supplied interval encloses the surface. Arrays broadcast, in metres.
"""
from typing import NamedTuple
import numpy as np

class Bounds(NamedTuple):
    lo: np.ndarray
    hi: np.ndarray
    feasible: np.ndarray

def _floats(*values):
    if any(np.iscomplexobj(v) for v in values):
        raise ValueError('real-valued observations required')
    return np.broadcast_arrays(*(np.asarray(v,dtype=np.float64) for v in values))

def _slack(x,t):
    # hypot(x,t)-x, rationalized for positive x. Also exact at t=0.
    r=np.hypot(x,t)
    den=np.where(x>0,r,1.)
    u=np.where(x>0,t,0.)/den
    return np.where(x>0,t*u/(1.+np.maximum(x,0.)/den),r-x)

def safe_depth(initial,lower,upper,tau=0.,max_error=np.inf):
    """Interval of nonnegative depths satisfying both requirements on every truth.

    For each true Z in [lower,upper] require |a-Z| <= max_error and
    (a-Z)**2 <= (initial-Z)**2 + tau**2. Zero is a mathematical bound only.
    A client converting to disparity must impose positive physical depth limits.
    """
    b,l,h,t,r=_floats(initial,lower,upper,tau,max_error)
    if not (all(np.isfinite(v).all() for v in (b,l,h,t)) and
            np.all((b>0)&(l>0)&(l<=h)&(t>=0)&(r>=0))):
        raise ValueError('positive depths, ordered endpoints and nonnegative budgets required')
    lo=np.maximum.reduce([np.zeros_like(b),b-_slack(h-b,t),h-r])
    hi=np.minimum(b+_slack(b-l,t),l+r)
    return Bounds(lo,hi,lo<=hi)

def clip_suggestion(initial,lower,upper,suggestion,tau=0.):
    """Clip a proposed positive depth. Does not require an independent suggestion."""
    a=np.asarray(suggestion)
    if np.iscomplexobj(a) or not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError('suggestion must be positive and finite')
    bounds=safe_depth(initial,lower,upper,tau)
    return np.clip(a,bounds.lo,bounds.hi)
