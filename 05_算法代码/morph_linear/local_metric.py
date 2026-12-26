"""Gram action for R105's full-grid detail. No truth, model labels or scorer imports."""
import numpy as np
from guarded_detail.operators import N, PIXELS


def matrices():
    # Each 1-D sample splits unit weight over all windows containing it.
    idx=np.arange(N)[None,:]-np.arange(N-4)[:,None]
    inside=(0<=idx)&(idx<5)
    share=inside/inside.sum(axis=0)
    total=share.sum(axis=1,keepdims=True)
    pos=idx-(idx*share).sum(axis=1,keepdims=True)/total
    mean=share/np.sqrt(total)
    slope=pos*share/np.sqrt((pos**2*share).sum(axis=1,keepdims=True))
    c=mean.T@mean
    u=slope.T@slope
    c.flags.writeable=u.flags.writeable=False
    return c,u


C,U=matrices()


def gram(z):
    """H^T H, including edge-dependent weights. Shape (...,65,65)."""
    return (z-((C+U)@z)@C-(C@z)@U)/PIXELS


def inner(a,b):
    return (a*b).sum(axis=(-1,-2))
