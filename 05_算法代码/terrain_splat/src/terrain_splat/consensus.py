"""Order interventions for scalar disparity gradients. No image loading or ground truth."""
from __future__ import annotations

import numpy as np

def _arrays(g,h):
    if type(g) is not type(h) or g.shape!=h.shape or g.dtype!=h.dtype:
        raise ValueError('Use two tensors of equal shape, backend and floating dtype.')
    if isinstance(g,np.ndarray):
        if g.dtype.kind!='f':
            raise TypeError('Floating gradients required')
        return np
    import torch
    if not isinstance(g,torch.Tensor) or not g.is_floating_point() or g.device!=h.device:
        raise TypeError('Floating tensors on one device required')
    return torch

def common_gradient(g,h):
    """Nearest point to zero in each scalar gradient interval, for arrays or torch."""
    lib=_arrays(g,h)
    lo=lib.minimum(g,h)
    hi=lib.maximum(g,h)
    zero=lib.zeros_like(lo)
    return lib.maximum(lo,zero)+lib.minimum(hi,zero)

def signed_vote(g,h):
    lib=_arrays(g,h)
    agree=((g>0)&(h>0))|((g<0)&(h<0))
    return lib.where(agree,(g+h)*.5,lib.zeros_like(g))

def update(v,*,rate=.01,scale=.005):
    """Zero momentum, odd saturating step. Units are disparity pixels."""
    if not 0<rate or not 0<scale:
        raise ValueError('A positive update limit and saturation scale are required.')
    return -rate*(v/(abs(v)+scale))

def match_movement(step,amount,limit=.01):
    """Torch negative control. Match L1 movement by rescaling, preserving signs and zeros.

    For sorted magnitudes w and target t, sum min(limit,l*w) <= k limit +
    l sum(w[k:]) for all k. Equality holds at the actual number of saturated
    coordinates, so the largest required nonnegative multiplier is exact.
    If the budget is infeasible we saturate the support. The caller checks it.
    """
    import torch
    if limit<=0 or step.numel()==0:
        raise ValueError('Positive limit and nonempty field required')
    a=step.detach().abs().double()
    w=torch.sort(a.flatten(),descending=True).values
    tail=w.flip(0).cumsum(0).flip(0)
    k=torch.arange(len(w),dtype=torch.float64,device=step.device)
    amount=torch.as_tensor(amount,dtype=torch.float64,device=step.device)
    feasible=torch.minimum(amount.clamp_min(0),(w>0).sum().double()*limit)
    lam=torch.where(tail>0,(feasible-k*limit)/tail.clamp_min(1e-300),0.).max().clamp_min(0.)
    return ((a*lam).clamp_max(limit)*step.sign()).to(dtype=step.dtype)
