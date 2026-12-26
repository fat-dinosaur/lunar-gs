"""R094, one-sided fixed affine contrasts. All bounds are pre-action, in m^2."""
import math
import numpy as np
from guarded_detail.operators import check, base, dual, factor, stress, need
from guarded_detail import choose
from guarded_detail.segments import window
from .bank import ACTIVE, form, INITIAL
from .waves import pooled

MODES=("nominal","stress","segment","calibrated")
DELTA=.05
CAL=.01


def terms(y,names):
    check(y)
    b=base(y)
    d,eig,fro=form(y,names)
    q=dual(d)
    c=(q*(y-b)).sum(axis=(-1,-2))
    v=np.stack([(L(q)**2).sum(axis=(-1,-2)) for L in (factor,stress)])
    return b,d,c,v,eig,fro


def schedule(names,eig,fro,cost):
    beta=np.empty_like(fro)
    penalty=np.empty_like(fro)
    for j,(name,spec) in enumerate(zip(names,eig,strict=True)):
        scale=1.6 if name=="detail" else 1.16
        # All terms here depend only on the two endpoint models, never on y.
        b=np.maximum(scale*np.sqrt((fro[:,:,j]+np.sum(spec**2,axis=-1))/(2*cost)),
                     np.maximum(1.4*spec[:,:,-1],1e-12))
        beta[:,:,j]=b
        penalty[:,:,j]=b*(cost-np.log1p(-spec/b[:,:,None]).sum(axis=-1))
    return beta,penalty


def line(a,u):
    return a[0]+u*(a[1]-a[0])


def envelope(beta,p,v,lo,hi):
    """Perspective chord + piecewise upper enclosure of the linear-fractional term."""
    need(0<=lo<=hi<=1,"segment")
    if lo==hi:
        return line(p,lo)+line(v,lo)/(2*line(beta,lo))
    nodes=np.linspace(lo,hi,65)[:,None,None]
    main=line(p,nodes)
    ratio=line(v,nodes)/(2*line(beta,nodes))
    return np.max(np.maximum(main[1:],main[:-1])+np.maximum(ratio[1:],ratio[:-1]),axis=0)


def apply(y,names,data,noise):
    if noise not in MODES:
        raise ValueError("unregistered noise model")
    b,d,c,v,eig,fro=data
    allocated=CAL if noise=="calibrated" else 0.
    wave_share=0. if names==INITIAL else .008
    cost=math.log(4*2*len(names)/(DELTA-allocated-wave_share))
    lo,hi=window(y) if noise=="calibrated" else dict(nominal=(0.,0.),stress=(1.,1.),
                                                      segment=(0.,1.))[noise]
    beta,p=schedule(names,eig,fro,cost)
    upper=envelope(beta,p,v,lo,hi)
    keep=[]
    if wave_share:
        extra,bound,keep=pooled(y,b,lo,hi,wave_share)
        if names==ACTIVE and keep:
            # Keep the simplex constraint even on the unpooled dictionary.
            extra=extra/len(keep)
            bound=bound/len(keep)
        d=np.concatenate([d,extra[None,:,:]])
        c=np.column_stack((c,(dual(extra)*(y-b)).sum(axis=(-1,-2))))
        upper=np.column_stack((upper,bound))
        names=(*names,"waves")
    need(np.isfinite(upper).all(),"invalid envelope")
    safe=c-upper-1e-10
    step,note=choose(d,safe)
    proposed=b+step
    check(proposed)
    note.update(noise=noise,interval=[lo,hi],names=list(names),cost=cost,
                group_delta=DELTA,calibration_delta=allocated,wave_delta=wave_share,waves=keep,
                slopes=safe.tolist(),upper=upper.tolist(),
                moved=bool(any(note["weights"])))
    return {"plane":b,"update":proposed},note


def predict(y,*,noise="nominal"):
    """One full observation only. Choose one model before inspecting the measurement."""
    return apply(y,ACTIVE,terms(y,ACTIVE),noise)
