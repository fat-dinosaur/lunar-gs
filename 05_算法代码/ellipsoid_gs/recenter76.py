"""R370. Full camera-frame Gaussian relocation from rectified stereo, CPU only.

All camera distances and scales are in m. Image coordinates are pixel centres.
d=u_left-u_right in px, u increasing right, v down. No file or evaluation inputs.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .field import KEYS, matrices, validate
else:
    from field import KEYS, matrices, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _jac(rig, x):
    z = x[:, 2]
    f = np.array([rig.fx, rig.fy])
    j = np.zeros((len(x), 3, 3))
    j[:, 0, 0] = rig.fx/z
    j[:, 1, 1] = rig.fy/z
    j[:, :2, 2] = -(x[:, :2]/z[:, None])*f/z[:, None]
    j[:, 2, 2] = -(rig.fx*rig.base/z)/z
    return j


def project(rig, state):
    """Return centres (u,v,d) and unfiltered joint tangent covariance, in px and px²."""
    validate(state)
    x = state['xyz'].astype(float)
    q = np.column_stack((rig.project(x), rig.fx*rig.base/x[:, 2]))
    axes = matrices(state['quat'].astype(float))*state['scale'][:, None, :]
    linear = _jac(rig, x) @ axes
    cov = linear @ linear.swapaxes(1, 2)
    require(np.isfinite(q).all() and np.isfinite(cov).all(), 'nonfinite projection')
    return q, cov


def transport(rig, state, delta_px):
    """Pure operation. Preserve the full (u,v,d) covariance, translating only d."""
    n = validate(state)
    step = np.asarray(delta_px, float)
    require(step.shape == (n,) and np.isfinite(step).all(), 'delta')
    out = {k: state[k].copy() for k in KEYS}
    mask = step != 0
    if not mask.any():
        return out
    x = state['xyz'][mask].astype(float)
    d = rig.fx*rig.base/x[:, 2] + step[mask]
    require((d > 0).all() and np.isfinite(d).all(), 'invalid target disparity')
    moved = rig.inverse(rig.project(x), d)
    old = matrices(state['quat'][mask].astype(float))*state['scale'][mask, None, :]
    screen = _jac(rig, x) @ old
    try:
        basis = np.linalg.solve(_jac(rig, moved), screen)
        u, axes, _ = np.linalg.svd(basis)
    except np.linalg.LinAlgError as exc:
        raise ValueError('singular transport') from exc
    require(np.isfinite(axes).all() and (axes[:, 2] > 1.e-8*axes[:, 0]).all(),
            'numerically singular axes')
    u[:, :, 2] *= np.sign(np.linalg.det(u))[:, None]
    quat = Rotation.from_matrix(u).as_quat()[:, [3, 0, 1, 2]]
    for k, value in [('xyz', moved), ('scale', axes), ('quat', quat)]:
        out[k] = out[k].astype(float)
        out[k][mask] = value
    validate(out)
    _, actual = project(rig, out)
    expect = screen @ screen.swapaxes(1, 2)
    norm = lambda a: np.linalg.norm(a, axis=(1, 2))
    require((norm(actual[mask]-expect) <= 1.e-8*norm(expect)).all(), 'projection drift')
    return out


_TO_RIGHT = np.array([[1., 0., -1.], [0., 1., 0.]])


def views(rig, state):
    """Centre-sorted CPU splats, black background. This is not the CUDA renderer."""
    q, cov = project(rig, state)
    results = []
    for eye in (0, 1):
        uv = q[:, :2] if not eye else q @ _TO_RIGHT.T
        screen = cov[:, :2, :2] if not eye else _TO_RIGHT @ cov @ _TO_RIGHT.T
        screen = screen+.3*np.eye(2)
        conic = np.linalg.inv(screen)
        h, w = rig.height, rig.width
        trans = np.ones((h, w))
        color = np.zeros((h, w))
        az = np.zeros((h, w))
        share = np.zeros(len(q))
        z = state['xyz'][:, 2]
        for i in np.lexsort((state['id'], z)):
            a = state['alpha'][i]
            if a < 1/255:
                continue
            cx, cy = uv[i]
            rx, ry = np.sqrt(np.diag(screen[i])*2*np.log(255*a))
            x0, x1 = max(0, int(np.ceil(cx-rx))), min(w, int(np.floor(cx+rx))+1)
            y0, y1 = max(0, int(np.ceil(cy-ry))), min(h, int(np.floor(cy+ry))+1)
            if x0>=x1 or y0>=y1:
                continue
            dx, dy = np.arange(x0,x1)-cx, np.arange(y0,y1)[:,None]-cy
            m = conic[i]
            al = np.minimum(.99, a*np.exp(-.5*(dx*dx*m[0,0]+2*dx*dy*m[0,1]+dy*dy*m[1,1])))
            al[al<1/255] = 0.
            footprint = al.sum()
            if footprint == 0:
                continue
            sl = np.s_[y0:y1,x0:x1]
            t = trans[sl]
            contribution = t*al
            color[sl] += contribution*state['gray'][i]
            az[sl] += contribution*z[i]
            share[i] = contribution.sum()/footprint
            t *= 1-al
        alpha = 1-trans
        depth = np.divide(az, alpha, out=np.zeros_like(alpha), where=alpha>1.e-6)
        results.append(dict(image=color, alpha=alpha, z=depth, visibility=share))
    return tuple(results)


MODES = ('volume', 'thin', 'window', 'plane', 'image', 'sheet')
# Layout [quadrant,sample], 4 x 16. Exclude central axes so each split has
# exactly two of the four rows per quadrant for every rounded centre.
I = np.stack([sx*np.tile(np.arange(1,5),4) for sy in (-1,1) for sx in (-1,1)])
J = np.stack([sy*np.repeat(np.arange(1,5),4) for sy in (-1,1) for sx in (-1,1)])


def support_geometry(cov):
    """Both footprints are unblurred. The last two outputs use screen quantities only."""
    a = cov[:, :2, :2]
    b = cov[:, :2, 2]
    g = np.linalg.solve(a, b[..., None])[..., 0]
    cond = cov[:, 2, 2] - (g*b).sum(1)
    right = _TO_RIGHT @ cov @ _TO_RIGHT.T
    slope = np.array([1.,0.])-g
    residual = right[:, 0, 0] - np.einsum('ni,nij,nj->n',slope,a,slope)
    # Orientation-preserving thin surface which fits both marginals.
    def horizontal(c):
        return c[:, 0, 0] - c[:, 0, 1]**2/c[:, 1, 1]
    ratio = np.sqrt(horizontal(right)/horizontal(a))
    sheet = np.column_stack((1.-ratio,(ratio*a[:,0,1]-right[:,0,1])/a[:,1,1]))
    require(np.isfinite(sheet).all() and np.isfinite(g).all() and
            (np.minimum(cond,residual)>=-1.e-10*np.maximum(1.,cov[:,2,2])).all(), 'moments')
    return a,g,np.sqrt(cond.clip(0.)),np.sqrt(residual.clip(0.)),sheet


def _grid(offsets, n):
    offsets = np.arange(-4.,4.25,.5) if offsets is None else np.asarray(offsets,float)
    if offsets.ndim==1:
        offsets = np.broadcast_to(offsets,(n,len(offsets)))
    require(offsets.ndim==2 and len(offsets)==n and offsets.shape[1]>=3 and
            np.isfinite(offsets).all() and (np.diff(offsets,axis=1)>0).all() and
            (offsets[:,0]<=-1.5).all() and (offsets[:,-1]>=1.5).all() and
            (offsets==0).any(1).all(), 'need sorted offsets bracketing zero')
    return offsets


def _domain(q, geometry, grid, vl, vr_prefix):
    """Shared support for *all* controls, both interpolation neighbours, both folds."""
    n = len(q)
    _,g,sd,sd2,sheet = geometry
    h,w = vl.shape
    # Avoid casting arbitrarily far off-camera centres to integer indices.
    u,v = np.floor(np.clip(q[:,:2],-10,max(h,w)+10)+.5).astype(int).T
    x,y = u[:,None,None]+I, v[:,None,None]+J
    ok = (x>=0)&(x<w)&(y>=0)&(y<h)
    xx,yy = x.clip(0,w-1), y.clip(0,h-1)
    ok &= vl[yy,xx]
    du,dv = x-q[:,0,None,None], y-q[:,1,None,None]
    affine = lambda z: du*z[:,0,None,None]+dv*z[:,1,None,None]
    center = x-q[:,2,None,None]
    shift = affine(g)
    spread = (np.sqrt(3.)*np.maximum(sd,sd2))[:,None,None]
    thin = affine(sheet)
    lo = center-grid[:,-1,None,None]-np.maximum(np.maximum(0.,thin),shift+spread)
    hi = center-grid[:,0,None,None]-np.minimum(np.minimum(0.,thin),shift-spread)
    ok &= (lo>=0)&(hi<=w-1)&(hi<x)
    first = np.floor(lo.clip(0,w-1)).astype(int)
    last = np.ceil(hi.clip(0,w-1)).astype(int)
    ok &= vr_prefix[yy,last+1] == vr_prefix[yy,first]
    return ok.reshape(n,-1).all(1), x,y,du,dv


def _scores(left,right,x,y,weights,c):
    """Compute all 3 quadrature evaluations, even for delta-sheet controls.

    c[B,K,3,4,16] contains absolute continuous right centres. Rows stay integer.
    """
    require((c>=0).all() and (c<=right.shape[1]-1).all(), 'tap outside')
    xi = np.floor(c).astype(int)
    t = c-xi
    rows = y[:,None,None]
    other = (1-t)*right[rows,xi]+t*right[rows,np.ceil(c).astype(int)]
    ref = left[y,x][:,None,None]
    results = []
    train = (y%4)<2
    for split in (train, ~train):
        w = weights*split
        w = (w/w.sum(-1,keepdims=True))[:,None,None]
        a = ref-(ref*w).sum(-1,keepdims=True)
        b = other-(other*w).sum(-1,keepdims=True)
        aa = (a*a*w).sum(-1)
        bb = (b*b*w).sum(-1)
        corr = (a*b*w).sum(-1)/np.sqrt((aa*bb).clip(1.e-30))
        valid = ((aa>1.e-8)&(bb>1.e-8)).all((1,2,3))
        pool = (4*corr[:,:,0]+corr[:,:,1]+corr[:,:,2])/6
        results.append((pool,valid))
    return results


def _decide(grid, train, held):
    proposal, useful = train
    validation, checkable = held
    means = proposal.mean(2)
    check = validation.mean(2)
    i = np.arange(len(grid))
    z = np.argmax(grid==0,1)
    best = np.argmax(means,1)
    delta = grid[i,best]
    peak = means[i,best]
    runner = np.where(abs(grid-delta[:,None])>=1.5,means,-np.inf).max(1)
    votes = grid[i[:,None],proposal.argmax(1)]
    consensus = (abs(votes-delta[:,None])<=.5).sum(1)
    gain = peak-means[i,z]
    improvement = check[i,best]-check[i,z]
    tests = [
        (~useful,'texture'), (best==z,'retain'),
        ((best==0)|(best==grid.shape[1]-1),'endpoint'), (peak<.6,'fit_low'),
        (gain<.01,'fit_gain'), (peak-runner<.03,'ambiguity'), (consensus<3,'sectors'),
        (~checkable,'held_texture'), (check[i,best]<.6,'held_low'),
        (improvement<.01,'held_gain'), (check.max(1)-check[i,best]>.02,'held_rank'),
        ((validation[i,best]>validation[i,z]).sum(1)<3,'held_sectors')]
    why = np.select([test for test,_ in tests],[reason for _,reason in tests],default='move')
    return delta, why, means, check


@dataclass
class Update:
    state: dict
    delta_px: np.ndarray
    proposed_px: np.ndarray
    reason: np.ndarray
    fit_scores: np.ndarray
    check_scores: np.ndarray
    before: tuple
    after: tuple
    counters: dict


def _visible(pair):
    return np.minimum(pair[0]['visibility'],pair[1]['visibility'])>=.5


def relocate(rig, state, left, right, *, valid_left=None, valid_right=None,
             mode='volume', offsets=None, block=64):
    """Run one simultaneous, conservative proposal pass, returning a new full field.

    left/right: rectified float luminance [H,W]; invalid pixels must be masked out.
    offsets: K or N by K photo-only proposal displacements in pixels relative to
    the current disparity, strictly sorted and including zero; None uses 17 tests.
    No inputs are mutated. No observed labels participate in this function.
    """
    require(mode in MODES and isinstance(block,int) and block>0, 'mode/block')
    shape = (rig.height,rig.width)
    masks = []
    images = []
    for image,mask in ((left,valid_left),(right,valid_right)):
        a = np.asarray(image,float)
        m = np.ones(shape,bool) if mask is None else np.asarray(mask)
        require(a.shape==m.shape==shape and m.dtype==bool and
                np.isfinite(a[m]).all() and ((a[m]>=0)&(a[m]<=1)).all(), 'image/mask')
        masks.append(m)
        images.append(np.where(m,a,0.))
    prefix = np.pad((~masks[1]).cumsum(1),((0,0),(1,0)))
    q,cov = project(rig,state)
    grid = _grid(offsets,len(q))
    fit = np.full_like(grid,np.nan)
    held = np.full_like(grid,np.nan)
    reason = np.full(len(q),'support',dtype='<U20')
    proposed = np.zeros(len(q))
    before = views(rig,state)
    visible = _visible(before)
    taps = 0
    for lo in range(0,len(q),block):
        take = slice(lo,lo+block)
        geom = support_geometry(cov[take])
        A,g,sd,image_sd,sheet = geom
        allowed,x,y,du,dv = _domain(q[take],geom,grid[take],masks[0],prefix)
        # Conditioning of the *sampling* window; no blur in conditional geometry.
        inv = np.linalg.inv(A+np.eye(2))
        metric = (inv[:,0,0,None,None]*du**2+2*inv[:,0,1,None,None]*du*dv+
                  inv[:,1,1,None,None]*dv**2)
        weights = np.exp(-.5*metric)
        orient = (g[:,0]<1.) & np.isfinite(metric).all((1,2))
        enough = np.ones(len(x),bool)
        for folds in (y%4<2,y%4>=2):
            w = weights*folds
            enough &= (w.sum(-1)**2>=3*(w*w).sum(-1)).all(1)
        reason[take] = np.select([~allowed,~orient,~visible[take],~enough],
                                 ['support','fold','occluded','small'],default='pending')
        sel = np.flatnonzero(reason[take]=='pending')
        if not sel.size:
            continue
        k = lo+sel
        s = {'sheet':sheet,'window':np.zeros_like(g)}.get(mode,g)
        t = {'volume':sd, 'image':image_sd}.get(mode,np.zeros_like(sd))
        if mode in ('window','plane'):
            weights.fill(1.)
        base = x-q[take,2,None,None]-s[:,0,None,None]*du-s[:,1,None,None]*dv
        shifts = grid[k,:,None]+np.sqrt(3.)*t[sel,None,None]*np.array([0.,-1.,1.])
        coords = base[sel,None,None]-shifts[:,:,:,None,None]
        train, test = _scores(*images,x[sel],y[sel],weights[sel],coords)
        proposed[k], reason[k], fit[k], held[k] = _decide(grid[k],train,test)
        taps += coords.size

    # A rejected update may change another's depth order. Check the actual
    # re-rendered field after removing conflicts. Fail closed on cascading conflicts.
    passes = 0
    while True:
        delta = np.where(reason=='move',proposed,0.)
        updated = transport(rig,state,delta)
        if not delta.any():
            after = before
            break
        after = views(rig,updated)
        passes += 1
        conflicts = (delta!=0)&~_visible(after)
        if not conflicts.any():
            break
        reason[conflicts] = 'post_occluded'
        if passes>=3:
            reason[reason=='move'] = 'cascade'
    counters = dict(kernels=len(q), evaluated=int(np.isfinite(fit[:,0]).sum()),
                    attempts=grid.shape[1], pairs=int(taps), render_checks=passes,
                    visibility_lost=int((visible&~_visible(after)).sum()))
    return Update(updated,delta,proposed,reason,fit,held,before,after,counters)



def restart(model, left, right, **options):
    """One boundary between training segments; starts a NEW optimizer for every arm.

    Uses train_core.Model's interface without changing old parameters, gradients,
    optimizer or history. The caller supplies a trained model, not a depth map.
    """
    import torch
    state = model.export()
    result = relocate(model.k, state, left, right, **options)
    fresh = type(model)(model.k, {k:v.copy() for k,v in result.state.items()})
    if fresh.opt.state or any(p.grad is not None for p in fresh.params):
        raise ValueError('expected new optimizer')
    moved = torch.as_tensor(result.delta_px!=0, device=model.p.device)
    with torch.no_grad():
        fresh.a.copy_(model.a)
        fresh.c.copy_(model.c)
        fresh.p.copy_(model.p)
        fresh.p[:,2].add_(torch.as_tensor(result.delta_px,dtype=model.p.dtype,device=model.p.device))
        fresh.q[~moved] = model.q[~moved]
        fresh.s[~moved] = model.s[~moved]
        # A subsequent D step must not immediately undo the transported geometry by clamping.
        require(bool(((fresh.p[moved,2]>=48)&(fresh.p[moved,2]<=396)).all())
                and bool(((fresh.s[moved]>=-11)&(fresh.s[moved]<=-1.5)).all()),
                'outside existing trainer bounds')
    back = fresh.export()
    require(all(np.array_equal(back[k],state[k]) for k in KEYS[3:]), 'restart lineage or appearance')
    for k in KEYS[:3]:
        require(np.allclose(back[k],result.state[k],atol=2.e-6,rtol=2.e-6), 'restart drift '+k)
    return fresh, result
