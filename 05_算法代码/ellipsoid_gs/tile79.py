"""E079 原 E078 规则的空间执行器。只存当前双目像素集的完整旧事件链。

The old ordering rank is global even when whole bounding boxes are skipped.
No event order or summation order is inferred from the tile traversal.
"""
from time import perf_counter as clock
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
import birth78 as b
from birth78 import alg, cache, field, need, one, GRID, COLS, ROWS

HEIGHT = 48
CAP = b.MAX_EVENTS


def _active(layout, mask, k):
    """只跳过与所需像素集合无交集的整个核眼框，保留原框和 rank。"""
    uv, A, lo, hi, order = layout
    integral = mask.reshape(2, k.height, k.width).cumsum(1).cumsum(2)
    integral = np.pad(integral, ((0, 0), (1, 0), (1, 0)))
    x, y = lo.transpose(2, 0, 1)
    w, h = hi.transpose(2, 0, 1)
    eye = np.arange(2)
    touched = (integral[eye, h, w]-integral[eye, y, w]
               -integral[eye, h, x]+integral[eye, y, x])
    return uv, A, lo, np.where(touched[..., None] > 0, hi, lo), order


class Streaming:
    """永久保留全图旧渲染和计数。局部前后缀只在处理一批时存在。"""

    def __init__(self, k, src, check):
        self.cam = k
        self.src = src
        self.layout = cache._layout(k, src)
        self.depth = src['xyz'][self.layout[-1], 2].astype(float)
        length = 2*k.width*k.height
        self.counts = np.zeros(length, dtype=np.int64)
        base = np.zeros(length)
        self.check = check
        for j, i, p, g in cache._events(k, self.layout, True):
            self.counts[p] += 1
            base[p] += src['alpha'][i]*g*(float(src['gray'][i])-base[p])
            if j % 512 == 0:
                check()
        self.image = base.reshape(2, k.height, k.width)
        self.events = int(self.counts.sum())
        self.per_eye = self.counts.reshape(2, -1).sum(1).tolist()
        self.nbytes = self.image.nbytes+self.counts.nbytes+self.depth.nbytes
        self.batches = []
        self.active = None
        self.mask = None
        self.lazy = False
        self.stats = dict(written=0, max_resident=0, builds=0, fallback_queries=0)

    def settings(self, cap, check):
        need(0 < cap <= CAP, 'event cap')
        # Reserve room even for temporary arrays of a whole old ellipse.
        self.limit = min(cap, CAP-4*self.cam.height*self.cam.width-2)
        need(self.limit >= self.counts.max(), 'even one pixel exceeds the cap')
        self.check = check

    def _index(self, mask):
        need(self.active is None, 'stale tile')
        src, k = self.src, self.cam
        n, length = len(self.depth), len(mask)
        layout = _active(self.layout, mask, k)
        count = np.where(mask, self.counts, 0)
        starts = np.cumsum(count)-count
        total = int(count.sum())
        need(total <= self.limit, 'tile cap')
        self.check()
        pos = starts.copy()
        key = np.full(total+1, length*(n+1), dtype=np.int64)
        prefix = np.ones(total+1)
        tail = np.zeros(total+1)
        end = np.ones(length)
        base = np.zeros(length)
        for j, i, p, g in cache._events(k, layout):
            use = mask[p]
            p = p[use]
            ids = pos[p]
            key[ids] = p*(n+1)+j
            prefix[ids] = end[p]
            end[p] *= 1.-src['alpha'][i]*g[use]
            pos[p] += 1
            if j % 512 == 0:
                self.check()
        need(np.array_equal(pos, starts+count), 'forward event count')
        for j, i, p, g in cache._events(k, layout, True):
            use = mask[p]
            p = p[use]
            pos[p] -= 1
            base[p] += src['alpha'][i]*g[use]*(float(src['gray'][i])-base[p])
            tail[pos[p]] = base[p]
            if j % 512 == 0:
                self.check()
        need(np.array_equal(pos, starts), 'reverse event count')
        need(np.array_equal(base[mask], self.image.ravel()[mask]), 'reverse mismatch')
        index = cache.Index(k, self.depth, key, prefix, tail, end, self.image, 0.)
        self.stats['written'] += total
        self.stats['builds'] += 1
        self.stats['max_resident'] = max(self.stats['max_resident'], total)
        self.nbytes = max(self.nbytes, index.nbytes+self.counts.nbytes)
        self.check()
        return index

    def query(self, pixel, z):
        need(self.mask is not None and self.mask[pixel].all(), 'uncovered query')
        if self.active is not None:
            return self.active.query(pixel, z)
        # Exceptional dense single anchor. Gather both arrays in original positions
        # before any photometric fit. Never split a dot product across pixel shards.
        need(self.lazy, 'no active tile')
        self.stats['fallback_queries'] += 1
        keys = np.unique(pixel)
        ranks = np.broadcast_to(z, pixel.shape)
        T, B = np.empty(pixel.shape), np.empty(pixel.shape)
        mask = np.zeros_like(self.mask)
        lo = 0
        cdf = np.cumsum(self.counts[keys])
        while lo < len(keys):
            top = (cdf[lo-1] if lo else 0)+self.limit
            hi = int(np.searchsorted(cdf, top, side='right'))
            need(hi > lo, 'no progress')
            mask[keys[lo:hi]] = True
            idx = self._index(mask)
            use = mask[pixel]
            T[use], B[use] = idx.query(pixel[use], ranks[use])
            del idx
            mask[keys[lo:hi]] = False
            lo = hi
        return T, B


def _boxes(k, u, v):
    # Compute bounds from the *stored* geometry, including the right parallax.
    geom, ds, _, _ = b.geometry(k, u, v)
    if not len(ds):
        return ()
    uv, shape = one.project(k, geom)
    r = np.sqrt(cache.CUT*np.diagonal(shape, axis1=-2, axis2=-1))
    lo = np.floor((uv-r).min(0)-1).astype(int).clip(min=0)
    hi = np.ceil((uv+r).max(0)+2).astype(int)
    return [(e, slice(y, h), slice(x, w)) for e, ((x, y), (w, h)) in
            enumerate(zip(lo, hi, strict=True))]


def schedule(s, work, check, cap, height):
    """Reorder evaluation only. The caller writes back at the original anchor index."""
    need(isinstance(height, int) and height >= 1, 'height')
    idx = s.index
    idx.settings(cap, check)
    rect = [_boxes(idx.cam, u, v) for u, v in s.anchors]
    def submit(ids):
        mask = np.zeros(idx.image.shape, dtype=bool)
        # E078 maps zero-weight padding positions to pixel 0.
        mask.flat[0] = True
        for j in ids:
            for box in rect[j]:
                mask[box] = True
        mask = mask.ravel()
        num = int(idx.counts[mask].sum())
        if num > idx.limit and len(ids)>1:
            mid = len(ids)//2
            del mask
            submit(ids[:mid])
            submit(ids[mid:])
            return
        check()
        idx.mask = mask
        idx.lazy = num > idx.limit
        idx.batches.append(dict(anchors=ids, pixels=int(mask.sum()), events=num, lazy=idx.lazy))
        try:
            if not idx.lazy:
                idx.active = idx._index(mask)
            for j in ids:
                work(j)
                check()
        finally:
            idx.active = None
            idx.mask = None
            idx.lazy = False
    blocks = {}
    for j, (u, v) in enumerate(s.anchors):
        blocks.setdefault(v//height, []).append(j)
    for y in sorted(blocks):
        submit(sorted(blocks[y], key=lambda j:(s.anchors[j][1], s.anchors[j][0], j)))
    need(sorted(j for block in idx.batches for j in block['anchors']) == list(range(len(rect))),
         'anchor partition')


# The following input/anchor and scalar-fit branches preserve birth78.py arithmetic.
def prepare(k,images,src,valid,check=lambda: None):
    need(field.validate(src)>0 and all(src[key].dtype==np.float32 for key in field.KEYS[:5]),
         'require original single precision')
    ok = np.asarray(valid)
    x = np.asarray(images,float)
    need(ok.shape==x.shape==(2,k.height,k.width) and ok.dtype==bool and
         ((x[ok]>=0)&(x[ok]<=1)).all(),'photos')
    x = np.where(ok,x,0.)
    index = Streaming(k,src,check)
    residual = np.where(ok,x-index.image,0.)
    sig = np.array([alg._mad(r[::2][m[::2]]) for r,m in zip(residual,ok)])
    mask = ok[0].copy()
    mask[1::2] = False
    blur = lambda a: gaussian_filter(a.astype(float),1.3,mode='constant')
    score = abs(blur(mask*residual[0]))/np.maximum(blur(mask),1.e-16)
    y,xs = np.ogrid[:k.height,:k.width]
    w,h = k.width-56,k.height-8
    need(w>0 and h>0,'small camera')
    legal = (xs>=52)&(xs<k.width-4)&(y>=4)&(y<k.height-4)&ok[0,y-y%2,xs]
    score[~legal] = 0
    rows,cols = np.where((score>1.e-12)&(score==maximum_filter(score,9)))
    used = set()
    anchors,cells = [],[]
    for j in np.argsort(-score[rows,cols],kind='stable'):
        u,v = int(cols[j]),int(rows[j])
        cell = ((v-4)*ROWS//h)*COLS+(u-52)*COLS//w
        if cell not in used and all(max(abs(a-u),abs(b-v))>4 for a,b in anchors):
            anchors.append((u,v))
            cells.append(cell)
            used.add(cell)
    return alg.Scene(index,x,residual,ok,sig,anchors,GRID), cells


def retint(s,src):
    """Per anchor, one old event, full two-eye support. Does not change the scene."""
    k = s.index.cam
    center = {y*k.width+x:j for j,(x,y) in enumerate(s.anchors)}
    best = [dict(choices=0,reason='no_support',gain=0.) for _ in center]
    if not best:
        return best
    marks = np.full(k.height*k.width,-1,np.int32)
    for p,j in center.items():
        marks[p] = j
    # Match E078 order exactly: W=(T_before*alpha)*g. Updating T still
    # uses T_after=T_before*(1-alpha*g), not a rounded sum of contributions.
    end = np.ones(2*len(marks))
    def stream():
        for rank, i, p, g in cache._events(k, s.index.layout):
            if rank % 512 == 0:
                s.index.check()
            yield rank, i, p, g
            end[p] *= 1.-src['alpha'][i]*g

    def weight(rank,i,p,g):
        return end[p]*float(src['alpha'][i])*g
    def evaluate(i,hits,p,w):
        valid = s.valid.ravel()[p]
        mask = valid&((p//k.width%k.height)%2==0)
        r = s.residual.ravel()[p]
        den = (w[mask]**2).sum()
        for j in hits:
            best[j]['choices'] += 1
            if best[j]['reason']=='no_support':
                best[j]['reason'] = 'no_positive'
        if den<=0:
            return
        original = float(src['gray'][i])
        c = float(np.float32(np.clip(original+(w[mask]*r[mask]).sum()/den,.0002,.9998)))
        d = (c-original)*w
        gain = float(((2*r-d)*d)[mask].sum())
        uid = int(src['id'][i])
        if gain<=0:
            return
        status,stats = alg._gate(s,p,r,d)
        for j in hits:
            if (gain,-uid) > (best[j]['gain'],-best[j].get('id',uid)):
                best[j] = dict(choices=best[j]['choices'],reason=status,gain=gain,row=int(i),
                               id=uid,old=original,gray=c,groups=stats,support=len(p))
    pending = None
    for rank,i,p,g in stream():
        if pending is not None and pending[0]!=i:
            evaluate(*pending)
            pending = None
        if not p.size:
            continue
        if p[0]<len(marks):
            hits = marks[p]
            hits = hits[hits>=0]
            if hits.size:
                pending = (i,hits,p,weight(rank,i,p,g))
        elif pending is not None:
            _,hits,left,w = pending
            evaluate(i,hits,np.r_[left,p],np.r_[w,weight(rank,i,p,g)])
            pending = None
    if pending is not None:
        evaluate(*pending)
    return best



def propose_all(s,src,store,check,cap=CAP,height=HEIGHT,replay=None):
    timers = dict.fromkeys(('geometry','lookup','joint','color','flat','front','ncc'),0.)
    sources = {key:[None]*len(s.anchors) for key in dict.fromkeys(b.SOURCES.values())}
    nominations = dict.fromkeys(sources,0.)
    raw = [None]*len(s.anchors)
    legal = raw.copy()
    def work(j):
        u,v = s.anchors[j]
        bank = b.propose(s,u,v,timers)
        raw[j] = len(bank['legal'])
        legal[j] = len(bank['ds'])
        if replay is not None:
            old = replay(j)
            need(set(old)==set(bank), 'candidate fields')
            for key, x in bank.items():
                y = old[key]
                need(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),
                     'bank replay '+key)
            bank = old
        for key in sources:
            start = clock()
            sources[key][j] = b.nominate(s,j,bank,key)
            nominations[key] += clock()-start
        store(j,bank)
    schedule(s, work, check, cap, height)
    t = clock()
    old = retint(s,src)
    check()
    return sources,old,dict(raw=raw,legal=legal,seconds=timers,nomination=nominations,
        retint_s=clock()-t,tiles=s.index.batches,events_by_eye=s.index.per_eye,
        accounting=dict(s.index.stats, batch_limit=s.index.limit))
