"""R406. Frozen stereo centres, shared vertical width and two horizontal widths.

Only seed covariance changes. The counterfactual objective is used for proposals,
never to substitute the native82_read result of the exported field.
"""
import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from . import field, native82_field as make, native82_read as read
else:
    import field
    import native82_field as make
    import native82_read as read
need = make.need

ORDER = ('free','pin','narrow','edge','bridge','left','tied','dual',
         'no_anchor','no_anchor_narrow')
X = (.08, .285, .62)
RIGHT = (.20, .62, .90, 1.15)
BOTH = tuple(sorted(set(RIGHT+X)))
BRIDGE = (.08, .90, .08)
VAR = .30


def covariance(k, seed):
    # Native screen Jacobians, excluding the low-pass filter.
    axes = field.matrices(seed['quat'])*seed['scale'][:,None,:]
    x,y,z = seed['xyz'].T
    out = np.empty((len(x),2,2,2))
    for e in range(2):
        m = np.stack([(axes[:,0] - ((x-e*k.base)/z)[:,None]*axes[:,2])*(k.fx/z)[:,None],
                      (axes[:,1] - (y/z)[:,None]*axes[:,2])*(k.fy/z)[:,None]], axis=1)
        out[:,e] = m@m.swapaxes(1,2)
    return out


def write(k, base, widths, rho=.8):
    """Pull back a factor in the (u_left,u_right,v) chart to metric camera space."""
    need(-1 < rho < 1,'conditional correlation')
    active = np.flatnonzero(base['born']==1)
    out = {key:v.copy() for key,v in base.items()}
    goal = covariance(k,base)
    need(widths.shape==(len(base['id']),3) and np.isfinite(widths).all()
         and (widths>0).all(),'widths')
    for s in range(0,len(active),8192):
        i = active[s:s+8192]
        l,r,t = widths[i].T
        p = base['xyz'][i]
        z = p[:,2]
        D = k.fx*k.base/z
        # D = u_left - u_right + offset. Independent of v.
        F = np.zeros((len(i),3,3))
        F[:,0,0], F[:,1,2] = l,t
        F[:,2,0], F[:,2,1] = l-rho*r, -np.sqrt(1-rho*rho)*r
        H = np.zeros_like(F)
        H[:,0,0], H[:,1,1] = z/k.fx, z/k.fy
        H[:,:,2] = -p/D[:,None]
        U, scale, _ = np.linalg.svd(H@F)
        U[:,:,2] *= np.sign(np.linalg.det(U))[:,None]
        q = Rotation.from_matrix(U).as_quat()[:,[3,0,1,2]]
        q[q[:,0]<0] *= -1
        out['scale'][i],out['quat'][i] = scale,q
        goal[i] = 0.
        goal[i,0,0,0],goal[i,1,0,0] = l*l,r*r
        goal[i,:,1,1] = t[:,None]**2
    return out,goal


def edge_mask(depth):
    mask = np.zeros_like(depth,dtype=bool)
    for m,d in ((mask,depth),(mask.T,depth.T)):
        high = abs(np.diff(d,axis=1))>.010
        m[:,1:] |= high
        m[:,:-1] |= high
    return mask.ravel()


def propose(data, params, base, role, choices=None):
    """Return an independent eight-array field plus target 2D covariances."""
    k = data.camera
    need(len(base['id'])==data.old.size and np.array_equal(
         base['id'],np.arange(data.old.size,dtype=np.int64)),'dense row-major centres')
    if role in ('left','dual','tied','bridge'):
        widths = (np.tile(BRIDGE,(len(base['id']),1)) if role=='bridge' else choices[role])
        return write(k,base,widths)
    seed = {key:v.copy() for key,v in base.items()}
    goal = covariance(k,base)
    h = base['born']==1
    if role=='pin':
        par = dict(params,sx=np.full_like(params['D'],.285),sy=np.full_like(params['D'],.285))
        alt = make.lift(data,par)
        for key in ('scale','quat'):
            seed[key][h] = alt[key][h]
        goal[h] = covariance(k,alt)[h]
    elif role in ('narrow','edge','no_anchor_narrow'):
        if role=='edge':
            h &= edge_mask(params['z'])
        seed['scale'][h] *= .16
        goal[h] *= .16**2
    else:
        need(role in ('free','no_anchor'),'role')
    return seed,goal


def targets(k, base, eye):
    """Z proxy, not a measured depth. Nearest centre per integer site wins on the right."""
    need(k.width*k.height<2**62,'canvas size')
    uv = np.floor(k.project(base['xyz'],eye)+.5).astype(np.int64)
    p = uv[:,1]*np.int64(k.width)+uv[:,0]
    need((p>=0).all() and (p<k.width*k.height).all(),'projection bounds')
    z = np.full(k.height*k.width,np.inf)
    np.minimum.at(z,p,base['xyz'][:,2])
    return np.where(np.isfinite(z),z,0.).reshape(k.height,k.width)


def loss(eye, alpha, moment, image, zref, gray):
    ans = alpha>1.e-6
    z = np.divide(moment,alpha,out=np.zeros_like(moment),where=ans)
    geo = np.where(zref>0,np.log1p(np.where(ans,np.minimum(abs(z-zref),1.),1.)/.010),0.)
    if not eye:
        return geo
    return .24*geo+.5*(image-gray)**2+.15*(alpha<.5)+.02*(~ans)


def _events(k, state, eye, use, menu):
    """Sorted per-band layers, including zeros for new support beyond the baseline."""
    uv,(A,B,C),sd = read.conics(k,state,eye,VAR)
    W,H = k.width,k.height
    need(W*H<2**62 and uv.dtype==np.float64,'safe image')
    x0,y0 = np.floor(uv+.5).astype(np.int64).T
    if menu:
        sx = max(BOTH) if eye else max(X)
        sy = max(X)
    else:
        sx = sy = 0.
    rx,ry = np.ceil(3.*np.maximum(sd.max(axis=1),
                      np.sqrt(np.array([sx,sy])**2+VAR))).astype(np.int64)
    need(max(rx,ry)<=8,'radius')
    for top in range(0,H,16):
        bot = min(top+16,H)
        ids = np.flatnonzero((y0+ry>=top)&(y0-ry<bot)).astype(np.int64)
        if not ids.size:
            continue
        chunks = []
        for j in range(-ry,ry+1):
            y = y0[ids]+j
            i = ids[(y>=top)&(y<bot)]
            if not i.size:
                continue
            y = y0[i]+j
            dy = y-uv[i,1]
            for step in range(-rx,rx+1):
                x = x0[i]+step
                dx = x-uv[i,0]
                q = A[i]*dx**2 + (2*B[i]*dy)*dx + C[i]*dy**2
                inside = q<=9.
                if menu:
                    inside |= ((state['born'][i]==1)&
                               (dx*dx/(VAR+sx*sx)+dy*dy/(VAR+sy*sy)<=9.+1.e-10))
                h = np.flatnonzero(inside&(x>=0)&(x<W))
                h = h[use[y[h],x[h]]]
                if h.size:
                    p = y[h]*np.int64(W)+x[h]
                    a = np.where(q[h]<=9.,state['alpha'][i[h]]*np.exp(-.5*q[h]),0.)
                    chunks.append((p,i[h],a,dx[h]**2,dy[h]**2))
        if chunks:
            p,i,a,xx,yy = [np.concatenate(col) for col in zip(*chunks)]
            need(p.dtype==i.dtype==np.int64,'narrow address')
            order = np.lexsort((state['id'][i], state['xyz'][i,2], p))
            yield p[order],i[order],a[order],xx[order],yy[order]


def _layers(p,i,a,state):
    """Exclusive transmittance and grouped sums in alpha, unnormalised depth and gray."""
    first = np.flatnonzero(np.r_[True,p[1:]!=p[:-1]])
    count = np.diff(np.r_[first,len(p)])
    prefix = np.r_[0.,np.cumsum(np.log1p(-a),dtype=np.float64)]
    logT = prefix[:-1]-np.repeat(prefix[first],count)
    T = np.exp(logT)
    w = T*a
    v = np.column_stack((w,w*state['xyz'][i,2],w*state['gray'][i]))
    return first,count,T,v,np.add.reduceat(v,first,axis=0)


def effects(data, base, eye, use):
    """Exact one-kernel replacements holding every other baseline kernel fixed."""
    k = data.camera
    ref = targets(k,base,eye).ravel()
    gray = data.gray[eye].ravel().astype(float)/255.
    horizontal = BOTH if eye else X
    n = len(base['id'])
    cost = np.zeros((len(X),len(horizontal),n))
    count_events = 0
    for p,i,a,xx,yy in _events(k,base,eye,use,True):
        first,count,T,weighted,total = _layers(p,i,a,base)
        # Already weighted layers behind each kernel, accumulated in reverse.
        cum = np.vstack((np.cumsum(weighted[::-1],axis=0)[::-1],np.zeros((1,3))))
        tail = cum[1:] - np.repeat(cum[first+count],count,axis=0)
        h = base['born'][i]==1
        g = i[h]
        count_events += len(g)
        if not len(g):
            continue
        idx = p[h]
        avg = np.repeat(total,count,axis=0)[h]
        z = ref[idx]
        obs = gray[idx]
        previous = loss(eye,*avg.T,z,obs)
        d = T[h,None]*np.column_stack((np.ones(len(g)),base['xyz'][g,2],base['gray'][g]))
        d -= tail[h]/(1.-a[h,None])
        xx,yy,orig = xx[h],yy[h],a[h]
        uid = np.unique(g)
        lo,hi = int(uid[0]),int(uid[-1])+1
        for t,v in enumerate(X):
            vy = yy/(v*v+VAR)
            for u,l in enumerate(horizontal):
                q = xx/(l*l+VAR)+vy
                change = np.where(q<=9.,base['alpha'][g]*np.exp(-.5*q),0.)-orig
                revised = avg+change[:,None]*d
                score = loss(eye,*revised.T,z,obs)-previous
                cost[t,u,lo:hi] += np.bincount(g-lo,weights=score,minlength=hi-lo)
    need(np.isfinite(cost).all(),'score')
    return cost,count_events


def optimise(data, base):
    """The vertical axis is shared, so exact minimisation of this surrogate separates."""
    masks,_ = data.masks()
    bridge,_ = write(data.camera,base,np.tile(BRIDGE,(len(base['id']),1)))
    left,nl = effects(data,bridge,0,masks[0])
    right,nr = effects(data,bridge,1,masks[1])
    lscore = left.min(1)
    options = right[:,[BOTH.index(x) for x in RIGHT]]
    rscore = options.min(1)
    row = np.arange(len(base['id']))
    ids = base['born']==1
    selections, stats = {}, dict(events=[nl,nr])
    for name in ('dual','left','tied'):
        if name=='tied':
            scores = np.stack([left[j,j]+right[j,BOTH.index(w)] for j,w in enumerate(X)])
        elif name=='left':
            scores = lscore
        else:
            scores = lscore+rscore
        t = scores.argmin(0)
        a = np.array(X)[t]
        if name=='tied':
            l,r = a,a
        else:
            l = np.array(X)[left.argmin(1)[t,row]]
            r = (np.full(len(t),.90) if name=='left' else np.array(RIGHT)[options.argmin(1)[t,row]])
        selections[name] = np.column_stack((l,r,a))
        stats[name] = dict(predicted_delta=float(scores[t,row][ids].sum()),
            counts={key:dict(zip(*_counts(v[ids]))) for key,v in zip(('l','r','t'),(l,r,a))})
    return selections,stats


def _counts(a):
    u,n = np.unique(a,return_counts=True)
    return [str(t) for t in u],n.tolist()
