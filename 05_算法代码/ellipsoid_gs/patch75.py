"""R367 同一既有候选库的四查匹配。无文件、标签、随机数或全局设置。

strict 是 R358 对照。admit 保留严格臂实测的端点。endpoints 还把
原来浪费在重复中心上的第四查用于胜端与中心的中点。
"""
import numpy as np

if __package__:
    from . import match74 as m
else:
    import match74 as m

POLICIES = ('strict', 'admit', 'endpoints')


def _query(right, yy, base, left, ll, shift):
    """与 match74._patches 同序做一次 49 点右窗查询。"""
    coord = base-shift
    u = np.floor(coord).astype(np.int32)
    t = coord-u
    b = right[yy,u]
    b += t*(right[yy,np.minimum(u+1,right.shape[1]-1)]-b)
    b -= b.mean(axis=1,keepdims=True)
    rr = (b*b).sum(axis=1)
    corr = (left*b).sum(axis=1)/np.sqrt(np.maximum(ll*rr,1.e-30))
    return np.where((ll > 49.e-8) & (rr > 49.e-8), np.clip(corr,-1.,1.), -2.)


def _vote(center, sample, policy):
    """仅按裸分提名一次。前三位置同分取小视差，第四次同分保留前三赢家。"""
    mid,lo,hi = sample(0.),sample(-1.),sample(1.)
    k = 2*mid-lo-hi
    fit = (mid > 0) & (lo >= -1) & (hi >= -1) & (mid > lo) & (mid > hi) & (k > 1.e-6)
    delta = np.divide(.5*(hi-lo),k,where=fit,out=np.zeros_like(mid)).clip(-.5,.5)
    best, step = mid, np.zeros_like(mid)
    if policy != 'strict':
        neg = (center > 1.) & (lo >= -1) & (lo >= mid)
        best = np.where(neg,lo,mid)
        pos = hi > best
        best = np.where(pos,hi,best)
        step = np.where(pos,1.,np.where(neg,-1.,0.))
        if policy == 'endpoints':
            delta = np.where(fit,delta,step*.5)
    fourth = sample(delta[:,None])
    take = (fourth > best) & (center+delta > 0)
    score = np.where(take,fourth,best)
    estimate = center+np.where(take,delta,step)
    eligible = fit if policy == 'strict' else score > 0
    return (mid,lo,hi,fourth), delta, eligible, estimate, score


def _patches(p, y, x, center, slopes, policy):
    yy = y[:,None]+m._J
    l = p.left[yy,x[:,None]+m._I]
    l -= l.mean(axis=1,keepdims=True)
    ll = np.sum(l*l,axis=1)
    a,b = slopes.T
    base = (x-center)[:,None]+(1.-a[:,None])*m._I-b[:,None]*m._J
    return _vote(center,lambda shift: _query(p.right,yy,base,l,ll,shift),policy)


def _audit(shape):
    log = {k:np.full(shape,np.nan) for k in ('delta','estimate','score','adjusted')}
    log['samples'] = np.full((*shape,4),np.nan)
    for k in ('eligible','competes','penalized','entered','left','updated'):
        log[k] = np.zeros(shape,bool)
    return log


def match(problem, slopes=None, *, details=False, block=4096, policy='strict', audit=None):
    """保留 match74.match 的输出与保护规则。audit 可传空字典接收逐槽记录。

    eligible 表示槽提名，competes 还要求原答保护未锁死。先提名，再按
    实际视差相对原双目是否严格超过 1 px 付费。每个槽只能更新一次。
    """
    if policy not in POLICIES:
        raise ValueError('policy must be strict, admit or endpoints')
    if audit is not None and (not isinstance(audit,dict) or audit):
        raise ValueError('audit 须为空字典或 None')
    if not isinstance(block,int) or block <= 0:
        raise ValueError('分块长度必须为正整数')
    p = problem
    shape = p.left.shape
    s = np.zeros((*shape,2)) if slopes is None else m._array(slopes,(*shape,2))
    absent = ~np.isfinite(s).all(axis=2)
    wide = ~absent & ((np.abs(s[...,0]) > .75) | (np.abs(s[...,1]) > .75))
    s[wide | absent] = 0.
    wide |= np.abs(s).sum(axis=2) > .75
    s[wide] = 0.
    zeroed = wide | absent
    raw = p.candidates[...,0]
    has = np.isfinite(raw)
    hold = has & ~p.usable[...,0]
    out = p.backup.copy()
    win = np.full(shape,-1,dtype=np.int8)
    compare = np.full(shape,-np.inf)
    contrasted = np.zeros(shape,bool)
    qualified = np.zeros(shape,bool)
    flat = np.zeros(shape,bool)
    tries = []
    log = _audit(p.candidates.shape) if audit is not None else None
    for slot in range(p.candidates.shape[2]):
        ys,xs = np.nonzero(p.usable[...,slot])
        tries.append(int(ys.size))
        for offset in range(0,len(ys),block):
            ids = slice(offset,offset+block)
            ix = ys[ids],xs[ids]
            center = p.candidates[...,slot][ix]
            samples,delta,peak,estimate,score = _patches(p,*ix,center,s[ix],policy)
            mid = samples[0]
            if slot == 0:
                flat[ix] = mid < -1
                compare[ix] = mid
            contrasted[ix] |= mid >= -1
            qualified[ix] |= peak
            penalty = has[ix] & (np.abs(estimate-raw[ix]) > 1.)
            adjusted = score-np.where(penalty,2/49,0.)
            competes = peak & ~hold[ix] & ~flat[ix]
            take = competes & (adjusted > compare[ix]+1.e-9)
            if log is not None:
                index = (*ix,slot)
                initial = has[ix] & (np.abs(center-raw[ix]) > 1.)
                log['samples'][index] = np.stack(samples,axis=1)
                for key,value in (('delta',delta),('eligible',peak),('competes',competes),
                                  ('estimate',estimate),('score',score),('adjusted',adjusted),
                                  ('penalized',peak & penalty),('entered',peak & ~initial & penalty),
                                  ('left',peak & initial & ~penalty),('updated',take)):
                    log[key][index] = value
            update = ix[0][take],ix[1][take]
            compare[update] = adjusted[take]
            win[update] = slot
            out[update] = estimate[take]
    reason = np.select([win >= 0,hold,flat,~p.usable.any(2),~contrasted,~qualified],
                       [0,2,3,1,4,5],default=6).astype(np.uint8)
    finite = np.isfinite(out)
    if np.any(has & ~finite) or np.any(finite & (out <= 0)):
        raise ArithmeticError('原答丢失或视差非正')
    if audit is not None:
        audit.update(log)
    if not details:
        return out
    counts = dict(total=out.size, raw=int(has.sum()), answered=int(finite.sum()),
                  filled=int((~has & finite).sum()), missing=int((~finite).sum()),
                  lost=int((has & ~finite).sum()), changed=int((has & (out != raw)).sum()),
                  bad_slopes=int(absent.sum()), wide_slopes=int(wide.sum()),
                  zeroed=int(zeroed.sum()), slots=tries, samples=196*sum(tries),
                  winners=[int((win == k).sum()) for k in range(len(tries))],
                  reasons={name:int((reason == k).sum()) for k,name in enumerate(m.REASONS)})
    return m.Match(out,win,zeroed,reason,counts)
