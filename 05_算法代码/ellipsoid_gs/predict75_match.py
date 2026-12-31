"""E075 五槽公共库、身份复赛、四查提名及无参考传播统计。"""
import sys
import numpy as np
import predict74 as old
import patch75

check = old.check
equal = np.testing.assert_array_equal
CONTROL = {'trained':'field','zero':'zero','photo':'photo'}
STRICT = ('trained','zero','photo','flip','ordered','thin','neutral','median')
DIAG = ('trained','ordered','photo','zero')
ARMS = [(k,k,'strict') for k in STRICT]+[(k+'_'+p,k,p) for p in ('admit','endpoints') for k in DIAG]


def bank(image, zer, cam, timed, store):
    inputs, fb = timed('image',old.pilot.photo_pair,image)
    with np.load(image,allow_pickle=False) as a:
        K = a['K']
        camera = dict(fx=K[0,0],fy=K[1,1],cx=K[0,2]-326,cy=K[1,2]-408,base=float(a['baseline_m']))
    check(all(cam[k]==x for k,x in camera.items()) and fb==cam['fx']*cam['base'],'camera')
    p = timed('absolute_and_stereo',old.match.photo_candidates,*inputs)
    d = p.candidates[...,0]
    simple = timed('simple',old.match.robust_slopes,d)
    z = old.pilot.frozen(zer/'adaptive/final_view.npz',fb)
    joint = timed('append_once',old.match.with_field,p,z)
    equal(p.candidates,joint.candidates[...,:4])
    equal(p.usable,joint.usable[...,:4])
    store('original',dict(d=d))
    store('zer',dict(d=z))
    store('common_bank',dict(bank=joint.candidates,usable=joint.usable,backup=joint.backup))
    return joint,{'photo':simple,'zero':np.zeros((*d.shape,2))}


class Capture:
    """只观察实际调用，不重算探点。坐标与去均值右窗沿用 E074 样本选择。"""
    def __init__(self, p):
        self.mask = old.selected(p.left.shape)
        self.parts = []
        self.queue = []
        self.slots = np.zeros(p.usable.shape[-1],dtype=int)
        self.calls = 0

    def __call__(self, frame, event, value):
        if event != 'return':
            return
        if frame.f_code is patch75._query.__code__:
            block = frame.f_back
            while block and block.f_code is not patch75._patches.__code__:
                block = block.f_back
            check(block is not None,'unexpected query')
            y,x = block.f_locals['y'],block.f_locals['x']
            pos = self.mask[y,x]
            data = frame.f_locals
            check(data['coord'].shape==(len(y),49),'window')
            self.calls += data['coord'].size
            self.queue.append((data['coord'][pos],data['b'][pos]))
        elif frame.f_code is patch75._patches.__code__:
            check(len(self.queue)==4,'query count')
            slot = frame.f_back.f_locals['slot']
            y,x = frame.f_locals['y'],frame.f_locals['x']
            self.slots[slot] += len(y)
            pos = self.mask[y,x]
            if pos.any():
                self.parts.append((y[pos],x[pos],np.full(pos.sum(),slot,np.int8),
                                   *(np.stack(v,axis=1) for v in zip(*self.queue,strict=True))))
            self.queue.clear()

    def run(self, p, slopes, policy):
        check(sys.getprofile() is None,'active profiler')
        log = {}
        sys.setprofile(self)
        try:
            result = patch75.match(p,slopes,policy=policy,details=True,audit=log)
        finally:
            sys.setprofile(None)
        equal(self.slots,p.usable.sum((0,1)))
        check(self.calls==result.counts['samples']==196*int(self.slots.sum()) and not self.queue,'budget')
        equal(np.isfinite(log['samples']).all(-1),p.usable)
        taps = {k:np.concatenate(a) for k,a in zip(('y','x','slot','xr','right'),
                                                    zip(*self.parts,strict=True),strict=True)}
        check(len(taps['x'])==int(p.usable[self.mask].sum()),'tap coverage')
        return result,log,taps


def fallback(p,r,policy):
    d = p.candidates
    src = np.where(np.isfinite(d[...,0]),0,np.where(np.isfinite(d[...,1]),1,4))
    hit = r.winner>=0
    fb = np.where(~hit & np.isfinite(p.backup),src,-1).astype('i1')
    equal(hit,r.reason==0)
    equal(p.backup[~hit],r.disparity[~hit])
    y,x = np.where(fb>=0)
    equal(d[y,x,fb[y,x]],r.disparity[y,x])
    y,x = np.where(hit)
    ix = y,x,r.winner[y,x]
    check(not r.counts['lost'] and p.usable[ix].all(),'support')
    move = abs(d[ix]-r.disparity[y,x])
    check(np.all(move <= (.5 if policy=='strict' else 1.)), 'winner range')
    return fb,int((move>0).sum())


def predict(key, name, policy, p, slope, lock74, timed, store):
    r,log,taps = timed('match_'+key,Capture(p).run,p,slope,policy)
    fb,refined = fallback(p,r,policy)
    counts = dict(**r.counts,fallback={str(i):int((fb==i).sum()) for i in (0,1,4)},refined=refined)
    data = dict(d=r.disparity,winner=r.winner,reason=r.reason,zeroed=r.zeroed,
                slopes=np.asarray(slope,dtype=np.float64),fallback=fb)
    trace = dict(mid=log['samples'][...,0],estimate=log['estimate'],score=log['score'],peak=log['eligible'])
    # 和 R364 一致的三个包可直接做整包 SHA-256 复赛。
    h = {}
    for suffix,arrays in [('',data),('_trace',trace),('_samples',taps)]:
        h[suffix] = store(key+suffix,arrays)
    if policy=='strict' and name in CONTROL:
        oldname = CONTROL[name]
        check(counts==lock74['counts'][oldname], 'control counts '+name)
        for suffix,digest in h.items():
            check(lock74['files'][oldname+suffix+'.npz']==digest, 'control '+name+suffix)
    won = r.winner[...,None]==np.arange(5)
    votes = {k:log[k] for k in ('samples','delta','adjusted','competes','penalized','entered','left','updated')}
    store(key+'_votes',votes)
    equal(log['estimate'][won],r.disparity[r.winner>=0])
    check(log['updated'][won].all(),'winner proposal')
    counts.update(tap_slots=len(taps['x']),eligible=int(trace['peak'].sum()),
                  competes=int(log['competes'].sum()),updated=int(log['updated'].sum()),
                  input_valid=int(np.isfinite(slope).all(2).sum()),active=int((~r.zeroed).sum()))
    for label in ('entered','left','penalized'):
        flag = log[label]
        counts[label] = dict(proposed=int(flag.sum()),competing=int((flag&log['competes']).sum()),
                             updated=int((flag&log['updated']).sum()),winner=int((flag&won).sum()))
    return counts


def change(bank,usable,a,b):
    """固定分母，分开槽切换、同中心切换、胜者与后备、同槽及有效性。"""
    x,y = a['d'],b['d']
    i,j = a['winner'],b['winner']
    support = usable.any(2)
    both = np.isfinite(x)&np.isfinite(y)
    dx = np.where(both,abs(x-y),0.)
    win = (i>=0)&(j>=0)
    swap = win & (i!=j)
    def center(s):
        return np.take_along_axis(bank,s.clip(0)[...,None],axis=2)[...,0]
    ia,ib = center(i),center(j)
    same = ia==ib
    def metrics(m):
        def count(z):
            return int((m & z).sum())
        return dict(n=int(m.sum()),both_answer=count(both),both_win=count(win),
                    swap=count(swap),distinct=count(swap & ~same),coincident=count(swap & same),
                    same_slot_move=count(win & (i==j) & (dx>0)),
                    win_to_fallback=count((i>=0)&(b['fallback']>=0)),
                    fallback_to_win=count((a['fallback']>=0)&(j>=0)),
                    fallback_source_change=count(a['fallback']!=b['fallback']),
                    support_lost=count(np.isfinite(x)&~np.isfinite(y)),
                    support_gained=count(~np.isfinite(x)&np.isfinite(y)),
                    both_missing=count(~np.isfinite(x)&~np.isfinite(y)),
                    moved=count(dx>0),gt01=count(dx>.1),gt1=count(dx>1.),
                    winner_index_change=count(i!=j),zeroing_change=count(a['zeroed']!=b['zeroed']))
    result = dict(full=metrics(np.ones_like(support)),usable=metrics(support))
    for label,v,w in [('active',~a['zeroed'],~b['zeroed']),
                      ('finite',np.isfinite(a['slopes']).all(2),np.isfinite(b['slopes']).all(2))]:
        result[label] = {k:metrics(support & sel) for k,sel in
                         [('both',v&w),('first',v&~w),('second',~v&w),('neither',~v&~w)]}
        for k in result['usable']:
            check(sum(row[k] for row in result[label].values())==result['usable'][k],'strata')
    return result


def contrasts(out,bank,usable,names):
    pairs = [('trained',k) for k in names if k!='trained']
    for a in DIAG:
        pairs.extend([(a,a+'_admit'),(a,a+'_endpoints'),(a+'_admit',a+'_endpoints')])
    result = {}
    def read(k):
        with np.load(out/(k+'.npz'),allow_pickle=False) as f:
            return dict(f)
    for a,b in dict.fromkeys(pairs):
        if a in names and b in names:
            result[a+'__'+b] = change(bank,usable,read(a),read(b))
    t = result['trained__flip']['usable']
    gate = dict(n=t['n'],swap=t['swap'],distinct=t['distinct'],coincident=t['coincident'],
                fraction=t['swap']/t['n'],pass_one=100*t['swap']>=t['n'])
    return gate,result
