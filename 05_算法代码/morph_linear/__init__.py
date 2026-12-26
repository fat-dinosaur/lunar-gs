"""Single-image morphology-aware updates with joint improvement bounds."""
import numpy as np
from guarded_detail import bank as rays
from guarded_detail.operators import check,need,remove
from .contrasts import calibrated,triple,ACTIVE,THIRD
from .local_metric import gram,inner
from . import energy as power

CUT=1.e-8
TINY=1.e-10


def select(b,d,slopes,meta,goal):
    need(goal in ("signed","strict"),"unknown amplitude target")
    m=rays(len(d))
    current=tuple(meta["names"][:-1])==ACTIVE
    if tuple(meta["names"][:-1])==THIRD or current:
        eye=np.eye(len(d))
        more=[t*v+(1.-t)*w for j,v in enumerate(eye) for k,w in enumerate(eye)
              if j!=k for t in (1/16,1/64,1/256,1/1024)]
        m=np.concatenate((m,more))
    need(np.isfinite(m).all() and m.min()>=0 and np.max(m.sum(axis=1))<=1.+1.e-14,
         "invalid positive witness")
    g=triple(d).reshape(3,len(d),-1)@d.reshape(len(d),-1).T
    g=(g+g.transpose(0,2,1))/2
    a=slopes@m.T
    r=np.maximum(0.,np.sum((m@g)*m,axis=2))
    div=r[0]-r[1]
    cross=np.divide(2*(a[0]-a[1]),div,out=np.zeros_like(div),where=abs(div)>1.e-20)
    trial=np.clip(np.vstack((np.ones(len(m)),cross,a[:2]/np.maximum(r[:2],1e-30))),0.,1.)
    vals=trial[None]*(2*a[:2,None]-trial[None]*r[:2,None])
    best=trial[vals.min(axis=0).argmax(axis=0),np.arange(len(m))]
    s=np.array([1.,.75,.5,.25,.125,.0625,.015625])[:,None]*best
    risk=s[None]*(2*a[:2,None]-s[None]*r[:2,None])
    gain=risk.min(axis=0)
    jump=s*a[2]
    detrended=remove(b) if current else b
    dual_b=gram(detrended)
    norm=float(inner(dual_b,detrended))
    c=m@inner(d,dual_b)
    mat=m@g[2]@m.T
    # For p=b+s*d_i/2, use any supported witness d_j with multiplier >=0.
    proj=2*a[2]-c
    diff=proj[None,None,:]-.5*s[:,:,None]*mat[None,:,:]
    hnorm=norm+s*c+.25*s*s*r[2]
    valid=r[2]>1e-18
    gap=((np.maximum(diff,0.)**2/np.maximum(r[2],1e-18))*valid).max(axis=2)
    gap=(gap-hnorm)/4
    energy=max(float(meta["energy_raw"]),0.)
    if current and energy>0:
        # Lower bound via (1-eta) A^2 plus a ray witness on the remaining eta A^2.
        for eta in (.125,.25,.375,.5,.625,.75,.875):
            diff=(2*eta*a[2]-c)[None,None,:]-.5*s[:,:,None]*mat[None,:,:]
            lift=((np.maximum(diff,0.)**2/np.maximum(r[2],1e-18))*valid).max(axis=2)
            gap=np.maximum(gap,(1-eta)*energy+(lift-hnorm)/(4*eta))
    if current:
        gap-=TINY
    need(np.all(np.isfinite(gap)) and np.all(np.isfinite(gain)) and
         np.isfinite(jump).all() and np.min(hnorm)>=-1.e-10,"invalid bound")
    ok=gain>=CUT
    signed=ok&(jump>TINY)
    strict=signed&(gap>TINY)
    eligible=strict if goal=="strict" else signed
    score=np.where(eligible,gain,-1.)
    i,j=np.unravel_index(score.argmax(),score.shape)
    moved=bool(eligible[i,j])
    weights=m[j]*s[i,j] if moved else np.zeros(len(d))
    step=(weights@d.reshape(len(d),-1)).reshape(b.shape)
    out=b+step
    check(out)
    lb=2*slopes[:2]@weights-((g[:2]@weights)*weights).sum(axis=-1)
    lower=float(slopes[2]@weights)
    if moved and current:
        mid=remove(b+.5*step)
        u=gram(mid)
        mid_norm=float(inner(mid,u))
        proj=m@inner(d,u)
        verify=-np.inf
        for eta in (1.,.875,.75,.625,.5,.375,.25,.125):
            lift=(np.maximum(2*eta*a[2]-proj,0.)**2/np.maximum(r[2],1.e-18))*valid
            verify=max(verify,(1.-eta)*energy+(lift.max()-mid_norm)/(4*eta))
        gap[i,j]=min(gap[i,j],verify-TINY)
        need(np.isfinite(verify) and mid_norm>=-1.e-10,"invalid midpoint")
        need(lb.min()>=CUT and lower>TINY and (goal!="strict" or gap[i,j]>TINY),
             "failed final threshold recheck")
    need(weights.min()>=0. and weights.sum()<=1.+1e-12 and
         (not moved or (lb.min()>=CUT and lower>TINY)),"invalid action")
    why=("moved" if moved else "risk" if not ok.any() else "alignment" if not signed.any() else "gap")
    info=dict(meta,goal=goal,moved=moved,why=why,weights=weights.tolist(),lb=lb.tolist(),
              alignment_lb=lower,gap_lb=float(gap[i,j]) if moved else None,
              max_risk=float(gain.max()),max_alignment=float(a[2].max()),
              max_jump=float(jump[ok].max()) if ok.any() else None,
              max_gap=float(gap[signed].max()) if signed.any() else None)
    return {"plane":b,"update":out},info


def predict(y,*,noise="calibrated",goal="strict"):
    """The strict option requires a simultaneous lower bound on both amplitude factors."""
    b,d,slopes,meta=calibrated(y,noise,ACTIVE)
    # The preceding development revision spent the entire .01 on the lower endpoint.
    meta["energy_raw"]-=power.CORRECTION
    top=power.upper_rms(y,*meta["interval"])
    need(np.isfinite(top) and top>0,"invalid RMS upper bound")
    out,info=select(b,d,slopes,meta,goal)
    alignment=info["alignment_lb"]
    margin=info["gap_lb"]
    amp=(min(alignment,2*margin)/top if info["moved"] and goal=="strict" else
         None if info["moved"] else 0.)
    info.update(A_upper_m=top,B_gain_lb_m=alignment/top,amp_gain_lb_m=amp,
                group_delta=.05,energy_delta=power.COST-power.METER,rms_delta=power.METER)
    return out,info
