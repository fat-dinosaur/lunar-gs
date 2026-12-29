"""R298. Frozen lamp cost weights, scalar displacement fusion and local solvers."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from local_info import prepare, fit, divide, center, norm2, read

GRID = np.arange(-24,25)/32
OFFSETS = np.arange(-3,4)
D1 = np.array([-1,9,-45,0,45,-9,1],float)/60


def interpolation(grid):
    weights = []
    for i in OFFSETS:
        rest = OFFSETS[OFFSETS!=i]
        weights.append(np.prod((-grid[:,None]-rest)/(i-rest),axis=-1))
    return np.stack(weights,axis=-1)


KERNEL = interpolation(GRID)


def pick(cost):
    """Nearest-to-zero tie break, then smaller disparity, then a local parabola."""
    order = np.argsort(abs(GRID),kind="stable")
    i = order[np.argmin(cost[:,order],axis=1)]
    k = np.arange(len(i))
    j = i.clip(1,len(GRID)-2)
    a,b,c = (cost[k,j+h] for h in (-1,0,1))
    den = a+c-2*b
    dx = np.where((i==j)&(den>0),.5*divide(a-c,den),0.)
    return GRID[i]+dx.clip(-.5,.5)/32


def combine(lamp,weights):
    f = weights.sum(1)
    return divide((lamp*weights).sum(1),f)


def batch(stereo,sd):
    """[B,2 lights,2 eyes,H,W+6], same or broadcastable SD map, finite values.
    The three extra columns on each side are used for sampling only.
    """
    a = np.asarray(stereo,float)
    if a.ndim!=5 or a.shape[1:3]!=(2,2) or a.shape[4]<7 or a.shape[3]<1:
        raise ValueError("expected [B,2,2,H,W+6]")
    sd = np.broadcast_to(np.asarray(sd,float),a.shape)
    if not np.isfinite(a).all() or not np.isfinite(sd).all() or (sd<=0).any():
        raise ValueError("finite data and calibrated positive SD required")
    n,_,_,h,width = a.shape
    w = width-6
    x,y = np.meshgrid(np.arange(w)-(w-1)/2,np.arange(h)-(h-1)/2)
    x,y = x.ravel(),y.ravel()
    left,right = a[...,3:-3].reshape(n,2,2,-1).transpose(2,0,1,3)
    sl,sr = sd[...,3:-3].reshape(n,2,2,-1).transpose(2,0,1,3)
    right7 = sliding_window_view(a[:,:,1],7,axis=-1).reshape(n,2,h*w,7)
    g = right7 @ D1
    f = prepare(left,right,g,sl,sr)
    _,_,_,_,info,v,_,ok = f
    res = {}
    for key,p,free in (("linear",False,None),("plane",True,None),("plane_free",True,"second")):
        res[key] = fit(f,g,x,y,plane=p,free=free)[0]
    unit = prepare(left,right,g,np.zeros_like(sl),np.ones_like(sr))
    res["plane_iid"] = fit(unit,g,x,y,plane=True,calibrated=False)[0]

    # Each right candidate R(x-d) is a separate target in the centered regression.
    l = center(left)
    r = center((right7 @ KERNEL.T).swapaxes(-1,-2))
    el,er = norm2(l),norm2(center(right))
    cross = np.einsum("bln,blkn->blk",l,r)
    den = el[...,None]*norm2(r)
    cost = 1.-divide(cross**2,den).clip(0.,1.)
    texture = (el>1e-24*norm2(left)) & (er>1e-24*norm2(right))
    finite = texture.all(-1)
    grad = .5*(a[...,4:-2]-a[...,2:-4])
    power = norm2(grad.reshape(n,2,2,-1))
    raw = power.mean(-1)
    normalized = .5*(divide(power[:,:,0],el)+divide(power[:,:,1],er))
    energy = er/v.mean(-1)
    weights = dict(mean=np.ones_like(raw),gradient=raw,relative_g=normalized,
                   energy=energy,info_loss=info)
    for name,m in weights.items():
        objective = divide((cost*m[...,None]).sum(1),m.sum(1)[:,None])
        valid = finite & (m.sum(1)>0)
        if name in ("energy","info_loss"):
            valid &= ok
        res[name] = read(pick(objective),valid)
    res["max_loss"] = read(pick(cost.max(1)),finite)
    shifts = np.column_stack([pick(cost[:,i]) for i in (0,1)])
    res["strong"] = read(shifts[np.arange(n),np.argmax(raw,axis=1)],finite & (raw.sum(1)>0))
    res["shift_mean"] = read(shifts.mean(1),finite)
    res["shift_info"] = read(combine(shifts,info),ok & (info.sum(1)>0),
                             divide(1.,np.sqrt(info.sum(1))))
    # Diagnostics: weight assigned to lamp two (not effective objective curvature).
    shares = {k:divide(m[:,1],m.sum(-1)) for k,m in weights.items()}
    return res, shares


def estimate(stereo,sd):
    """One patch [2,2,H,W+6] and calibrated noise SD (same shape or broadcastable).
    Each result includes an explicit fallback flag and boundary flag.
    """
    result,_ = batch(np.asarray(stereo)[None,...],sd)
    return {k:dict(d_px=float(val.disparity[0]),valid=bool(val.valid[0]),
                   edge=bool(val.edge[0]),
                   sd_px=float(val.sd[0]) if val.sd is not None and val.valid[0] else None)
            for k,val in result.items()}
