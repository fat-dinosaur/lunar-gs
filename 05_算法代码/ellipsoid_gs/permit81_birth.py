"""R394 fixed-photograph sequential ellipsoid births, CPU, no label inputs."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
import permit81 as solver
import permit81_layers as layers
from permit81_layers import safe, field
import insert78 as classic

ARMS = ('keep','permit','post','prefix','grid','flat','ncc','joint','guard','retint')
PROTECTED = ('permit','post','prefix','grid','flat','ncc')
CUT = 4./255**2
ALL = [(0.,solver.CAP)]
SIZES = [1.25, 2., 3.]


def anchors(k, r, low, budget):
    w = np.zeros_like(r[0])
    w[::2] = 1.
    blur = lambda x: gaussian_filter(x,1.3,mode='constant')
    s = abs(blur(w*r[0]))/np.maximum(blur(w), 1.e-16)
    yy, xx = np.ogrid[:k.height,:k.width]
    s[(xx < low+4)|(xx >= k.width-4)|(yy < 4)|(yy >= k.height-4)] = 0.
    y, x = np.where((s > 1.e-12)&(s == maximum_filter(s,9)))
    result = []
    for j in np.argsort(-s[y,x],kind='stable'):
        u, v = int(x[j]), int(y[j])
        if all(max(abs(u-i),abs(v-h))>4 for i,h in result):
            result.append((u,v))
            if len(result)==budget:
                break
    return result


def groups(k, p, before, delta, sigma):
    y = p//np.int64(k.width)
    group = (y//k.height)*2 + (y%k.height)%2
    total = lambda x: np.bincount(group,weights=x,minlength=4)
    gain = total((2*before-delta)*delta)
    en = total(delta*delta)
    eff = en**2/np.maximum(total(delta**4), 1.e-300)
    guard = ((gain > np.maximum(.25*en,3.5*np.repeat(sigma,2)*np.sqrt(en))) & (eff>=3)).all()
    return bool(np.all(gain>CUT)), bool(guard), gain.tolist()


def retint(k, state, frame, images, u, v, sigma):
    box = safe.layout(k,state)
    T = np.ones(frame.C.size)
    residual = (images-frame.C).ravel()
    target = int(safe.flatten(0,v,u,k.height,k.width))
    selected = {}
    for _,i,p,g in safe.events(k,box):
        w = T[p]*float(state['alpha'][i])*g
        if target in p or i in selected:
            selected.setdefault(i,[]).append((p,w))
        T[p] *= 1.-state['alpha'][i]*g
    winner = None
    for i,chunks in selected.items():
        p,w = (np.concatenate(q) for q in zip(*chunks))
        fit = (p//k.width%k.height)%2==0
        den = w[fit]@w[fit]
        if den==0:
            continue
        r = residual[p]
        old = float(state['gray'][i])
        gray = float(np.float32(np.clip(old+(w[fit]@r[fit])/den,solver.LOW,solver.HIGH)))
        d = (gray-old)*w
        gain = float((2*r[fit]-d[fit])@d[fit])
        v = (gain,-int(state['id'][i]),int(i),gray)
        if gain>0 and (winner is None or v>winner):
            winner = v
    log = dict(u=u,choices=len(selected),reason='no_color')
    if winner is None:
        return state,frame,log
    gain,_,row,gray = winner
    changed = {key:val.copy() for key,val in state.items()}
    changed['gray'][row] = gray
    new = layers.compose(k,changed)
    delta = (new.C-frame.C).ravel()
    p = np.flatnonzero(delta)
    ok,_,mon = groups(k,p,residual[p],delta[p],sigma)
    log.update(row=row,gray=gray,fit=gain,groups=mon,reason='recolor' if ok else 'weak_color')
    return (changed,new,log) if ok else (state,frame,log)


def gridfit(r, x, B, parts):
    a = np.arange(2,20,dtype=float)/20
    a = a[np.logical_or.reduce([(a>=lo)&(a<=hi) for lo,hi in parts])]
    if not len(a):
        return None
    den = x@x
    if den<=0:
        return None
    c = np.clip((r@x)/a/den+(x@(x*B))/den,solver.LOW,solver.HIGH)
    d = a[:,None]*x*(c[:,None]-B)
    i = np.argmax(((2*r-d)*d).sum(1))
    # Choose a valid float32 representative of the winning nominal grid point.
    real = a[i]
    lo, hi = next((l,h) for l,h in parts if l<=real<=h)
    return solver.stored(r,x,B,[(max(lo,real-1.e-7),min(hi,real+1.e-7))])


def bounds(rule, frame, q):
    coeff = rule.coefficients(frame,q.pixel,q.dw,q.dm)
    return solver.intervals(coeff,0.,solver.CAP)


def nominate(k, images, state, frame, rule, u, v, ds, mode):
    near = ds[ds<=u-4]
    size = np.tile(SIZES,len(near))
    d = np.repeat(near,len(SIZES))
    geom = layers.geo(k,u,v,d,size)
    legal = layers.physical(geom)
    geom = {key:x[legal] for key,x in geom.items()}
    d,size = d[legal],size[legal]
    candidates = layers.sweep(k,state,geom)
    log = dict(u=u,v=v,raw=len(legal),legal=len(d),split=0,formal_only=0,reason='no_fit')
    residual = (images-frame.C).ravel()
    index = np.arange(len(d))
    if mode=='ncc':
        cc = classic.one._ncc(images,u,v-v%2,near)
        if not np.isfinite(cc).any():
            log['reason']='no_ncc'
            return None,log
        index = index[d == near[np.argmax(cc)]]
    gains = np.full(len(d),-np.inf)
    mats = {}
    def args(q):
        fit = (q.pixel//k.width%k.height)%2==0
        p = q.pixel[fit]
        return p,residual[p],q.x[fit],q.back[fit],q.g[fit]
    for i in index:
        q = candidates[i]
        p,r,x,B,g = args(q)
        parts = ALL
        if mode in PROTECTED and mode!='post':
            parts = bounds(rule,frame,q)
            log['split'] += int(len(parts)>1)
            if not parts or parts[-1][1] < solver.MIN:
                log['formal_only'] += 1
                continue
            if mode=='prefix':
                parts = parts[:1]
        if mode=='flat':
            front = (frame.W.ravel()[p]==0)|(float(geom['xyz'][i,2])<frame.Z.ravel()[p])
            x = g*np.where(front,1.,1.-frame.W.ravel()[p]).clip(0.,1.)
            B = np.where(front,frame.C.ravel()[p],0.)
        fn = gridfit if mode=='grid' else solver.stored
        mat = fn(r,x,B,parts)
        if mat is not None:
            mats[i] = mat
            gains[i] = mat[2]
    if not len(d) or gains.max()<=0:
        return None,log
    i = int(gains.argmax())
    q = candidates[i]
    log.update(d=float(d[i]),size=float(size[i]),selection_gain=float(gains[i]))
    parts = bounds(rule,frame,q)
    log['feasible'] = parts
    if mode in ('post','flat'):
        _, r, x, B, _ = args(q)
        mat = solver.stored(r,x,B,parts)
        if mat is None:
            log['reason']='no_usable_opacity'
            return None,log
    else:
        mat = mats[i]
    a,c,gain = mat
    log.update(alpha=a,gray=c,fit=gain)
    if gain<=0:
        log['reason']='negative'
        return None,log
    if mode=='guard':
        far = float(gains[abs(d-d[i])>1].max(initial=0.))
        log['far']=far
        if far>=.95*gain:
            log['reason']='rival'
            return None,log
    return layers.row(geom,i,a,c),log


def step(k, state, frame, images, rule, nold, row, log, sigma, mode, uid, born):
    """The new proposal and every earlier addition are checked against the new joint scene."""
    def refuse(reason):
        log['reason']=reason
        return state,frame
    trial = layers.append(state,row,step=born,uid=uid)
    vis = np.zeros((len(trial['id']),2))
    new = layers.compose(k,trial,vis)
    protection = rule.check(new)
    log['trial']=protection
    if mode in PROTECTED and not protection['ok']:
        return refuse('geometry')
    vals = vis[nold:]
    log['min_visible'] = float(vals.min())
    if vals.min() < .03:
        return refuse('invisible')
    tests = []
    for j in range(nold,len(trial['id'])):
        if j==len(trial['id'])-1:
            without = frame
        else:
            reduced = {key:np.delete(h,j,axis=0) for key,h in trial.items()}
            without = layers.compose(k,reduced)
        x = (new.C-without.C).ravel()
        p = np.flatnonzero(x)
        ok,strong,gs = groups(k,p,(images-without.C).ravel()[p],x[p],sigma)
        tests.append(gs)
        log['margins']=tests
        if not ok or (mode=='guard' and not strong):
            return refuse('weak' if j==len(trial['id'])-1 else 'interaction')
    log.update(reason='birth',uid=uid)
    return trial,new


def insert(k,images,old,*,limits,method='permit',budget=4,point=.040,edge=.020,
           step_number=None,first_id=None):
    """Return the full eight-array field and an audit trail. Metres, positive uL-uR px."""
    field.validate(old)
    if method not in ARMS or not isinstance(budget,int) or budget<1:
        raise ValueError('method or budget')
    if any(old[key].dtype!=np.float32 for key in field.KEYS[:5]):
        raise ValueError('float32 geometry and materials required')
    images = np.asarray(images,float)
    if images.shape!=(2,k.height,k.width) or not ((images>=0)&(images<=1)).all():
        raise ValueError('calibrated grayscale')
    lo, hi = limits
    if not 0<lo<=hi<k.width:
        raise ValueError('disparity band')
    ds = np.arange(np.ceil(2*lo),np.floor(2*hi)+1)*.5
    if not len(ds):
        raise ValueError('empty grid')
    state = {key:old[key].copy() for key in field.KEYS}
    frame = layers.compose(k,state)
    rule = solver.Rule.make(frame,frame.W>=.25,point,edge)
    residual = images-frame.C
    sigma = np.array([classic._mad(r[::2]) for r in residual])
    start = float(np.sum(residual**2))
    points = anchors(k,residual,ds[0],budget)
    trail = []
    uid = int(old['id'].max())+1 if first_id is None else first_id
    born = int(old['born'].max())+1 if step_number is None else step_number
    if born<=int(old['born'].max()) or uid<=int(old['id'].max()):
        raise ValueError('invalid counter')
    for u,v in points:
        if method=='keep':
            break
        if method=='retint':
            state,frame,record = retint(k,state,frame,images,u,v,sigma)
            record['v'] = v
        else:
            row,record = nominate(k,images,state,frame,rule,u,v,ds,method)
            if row is not None:
                state,frame = step(k,state,frame,images,rule,len(old['id']),row,
                                  record,sigma,method,uid,born)
                uid += int(record['reason']=='birth')
        trail.append(record)
    return state,dict(anchors=points,method=method,trace=trail,protection=rule.check(frame),
                      gain=start-float(np.sum((images-frame.C)**2)),sigma=sigma.tolist())
