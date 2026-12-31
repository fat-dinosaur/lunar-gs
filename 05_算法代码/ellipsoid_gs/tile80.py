"""E080 integer-safe spatial executor. No mutation of the frozen modules."""
from types import FunctionType, SimpleNamespace
import numpy as np
import tile79 as old
from tile79 import HEIGHT, CAP, one, need

I = np.int64
MAX = int(np.iinfo(I).max)
CUT = old.cache.CUT


def private(fn, **deps):
    """Clone function globals only; retain the original bytecode and closure."""
    need(set(deps)<=set(fn.__globals__), 'unknown dependency')
    return FunctionType(fn.__code__, dict(fn.__globals__, **deps), fn.__name__,
                        fn.__defaults__, fn.__closure__)


def capacity(length, width):
    for v in (length,width):
        if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)):
            raise TypeError('integer extent required')
    p,w = int(length),int(width)
    if min(p,w)<1 or p*w>MAX:
        raise OverflowError('key sentinel')
    return p*w


def checked(x,limit):
    a = np.asarray(x)
    if a.dtype.kind not in 'iu' or a.dtype.itemsize>8:
        raise TypeError('integer index required')
    if a.size and (int(a.min())<0 or int(a.max())>=limit):
        raise ValueError('index range')
    return a.astype(I,copy=False)


def encode(pixel, rank, length, width):
    capacity(length,width)
    p = checked(pixel,int(length))
    r = checked(rank,int(width))
    # Assigning into int64 after either operation cannot repair a narrow temporary.
    return p*I(width)+r


def flatten(eye,y,x,H,W):
    capacity(H,W)
    capacity(2,int(H)*int(W))
    e,v,u = checked(eye,2),checked(y,int(H)),checked(x,int(W))
    return (e*I(H)+v)*I(W)+u


def finite(*arrays):
    need(all(np.isfinite(x).all() for x in arrays),'nonfinite numeric value')


def dimensions(k,n):
    need(type(k.width)==type(k.height)==int and n>0,'plain integer dimensions')
    length = 2*capacity(k.width,k.height)
    # Computed before allocating buffers. Also bounds the old validated layout's int casts.
    capacity(length,n+1)
    need(length<CAP and np.dtype(np.intp).itemsize==8,'unsupported canvas')
    return length


def layout(k,src):
    dimensions(k,len(src['id']))
    uv,A,lo,hi,order = old.cache._layout(k,src)
    finite(uv,A)
    return uv,A,lo.astype(I),hi.astype(I),order.astype(I)


def events(k,box,reverse=False):
    uv,A,lo,hi,order = box
    for j in (range(len(order)-1,-1,-1) if reverse else range(len(order))):
        i = order[j]
        for e in (0,1):
            x,y = lo[i,e]
            w,h = hi[i,e]
            if x>=w or y>=h:
                continue
            a = A[i,e]
            u,v = uv[i,e]
            dx = (np.arange(x,w,dtype=I)-u)[None,:]
            dy = (np.arange(y,h,dtype=I)-v)[:,None]
            q = a[0,0]*dx**2+2*a[0,1]*dx*dy+a[1,1]*dy**2
            finite(q)
            r,c = np.nonzero(q<=CUT)
            p = flatten(e,r.astype(I,copy=False)+y,c.astype(I,copy=False)+x,k.height,k.width)
            yield j,i,p,np.exp(-.5*q[r,c])


def active(layout,mask,k):
    uv,A,lo,hi,order = layout
    summed = mask.reshape(2,k.height,k.width).cumsum(1,dtype=I).cumsum(2,dtype=I)
    summed = np.pad(summed,((0,0),(1,0),(1,0)))
    x,y = lo.transpose(2,0,1)
    w,h = hi.transpose(2,0,1)
    eye = np.arange(2,dtype=I)
    hits = summed[eye,h,w]-summed[eye,y,w]-summed[eye,h,x]+summed[eye,y,x]
    need((hits>=0).all(),'invalid integral')
    return uv,A,lo,np.where(hits[...,None]>0,hi,lo),order


class Index(old.cache.Index):
    """For a marked pixel subset, key rows are unique. Unmarked pixels stay inaccessible."""
    def __init__(self,k,depth,key,trans,suffix,end,image,mask):
        super().__init__(k,depth,key,trans,suffix,end,image,0.)
        self.mask = mask
        width = len(depth)+1
        sentinel = capacity(len(end),width)
        need(mask.dtype==bool and mask.shape==end.shape and key.dtype==I and key.ndim==1
             and len(key)>0 and key[-1]==sentinel and key[0]>=0
             and key.shape==trans.shape==suffix.shape,'key format or sentinel')
        finite(depth,end)
        need((depth>0).all() and (depth[1:]>=depth[:-1]).all(),'depth order')
        for i in range(0,len(key)-1,262144):
            a = key[i:i+262145]
            p,j = np.divmod(a[:-1],I(width))
            need((a[1:]>a[:-1]).all() and (j<len(depth)).all() and mask[checked(p,len(end))].all(),
                 'invalid event or chronology')
            finite(trans[i:i+262145],suffix[i:i+262145])

    def query(self,pixel,z):
        finite(z)
        p = checked(pixel,len(self.end))
        need(self.mask[p].all() and (np.asarray(z)>0).all(),'out of footprint or depth')
        rank = np.searchsorted(self.depth,z,side='right')
        width = self.depth.size+1
        target = encode(p,rank,len(self.end),width)
        slot = np.searchsorted(self.key,target)
        found = self.key[slot]//I(width)==p
        t = np.where(found,self.trans[slot],self.end[p])
        b = np.where(found,self.suffix[slot],0.)
        finite(t,b)
        return t,b


def windows(idx,geom):
    """Identical q arithmetic. Padding is masked before any multiply."""
    need(isinstance(idx,Streaming),'unbound windows')
    k = idx.cam
    uv,S = one.project(k,geom)
    finite(uv,S)
    need(np.max(abs(uv))<2**50,'centre outside integer range')
    radius = np.ceil(np.sqrt(CUT*np.diagonal(S,axis1=-2,axis2=-1)).max(axis=(0,1)))
    rx,ry = map(int,radius)
    need(0<=min(rx,ry) and max(rx,ry)<=64,'unsupported family')
    dy,dx = np.mgrid[-ry:ry+1,-rx:rx+1].reshape(2,-1).astype(I)
    x = np.rint(uv[:,:,0,None]).astype(I)+dx
    y = np.rint(uv[:,:,1,None]).astype(I)+dy
    u,v = x-uv[:,:,0,None],y-uv[:,:,1,None]
    A = np.linalg.inv(S)
    q = A[:,:,0,0,None]*u*u+2*A[:,:,0,1,None]*u*v+A[:,:,1,1,None]*v*v
    finite(q)
    hit = (q<=CUT)&(x>=0)&(x<k.width)&(y>=0)&(y<k.height)
    g = np.where(hit,np.exp(-.5*q),0.)
    p = flatten(np.arange(2,dtype=I)[None,:,None],np.where(hit,y,0),np.where(hit,x,0),k.height,k.width)
    p[~hit] = 0
    idx.stats['window_rows'] += len(p)
    idx.stats['lookup_samples'] += int(hit.sum())
    t,b = idx.query(p,geom['xyz'][:,2,None,None])
    return p,g,t*g,b


cache = SimpleNamespace(_layout=layout,_events=events,windows=windows,CUT=CUT)
_base_init = private(old.Streaming.__init__,cache=cache)
_base_query = old.Streaming.query


class Streaming(old.Streaming):
    def __init__(self,k,src,check):
        length = dimensions(k,len(src['id']))
        _base_init(self,k,src,check)
        need(self.counts.dtype==I and self.counts.shape==(length,) and
             self.events==sum(self.per_eye) and 0<=self.events<length*(len(self.depth)+1),'count bounds')
        finite(self.image)
        self.stats.update(window_rows=0,lookup_samples=0,safe_queries=0)

    def _index(self,mask):
        need(self.active is None and mask.dtype==bool and mask.shape==self.counts.shape,'tile mask')
        k,src = self.cam,self.src
        length,width = len(mask),len(self.depth)+1
        box = active(self.layout,mask,k)
        count = np.where(mask,self.counts,0)
        starts = np.cumsum(count,dtype=I)-count
        total = int(count.sum(dtype=I))
        need(0<=total<=self.limit,'tile cap')
        self.check()
        pos = starts.copy()
        key = np.full(total+1,capacity(length,width),dtype=I)
        prefix,tail = np.ones(total+1),np.zeros(total+1)
        end,base = np.ones(length),np.zeros(length)
        for j,i,p,g in events(k,box):
            use = mask[p]
            p = p[use]
            ids = pos[p]
            key[ids] = encode(p,j,length,width)
            prefix[ids] = end[p]
            end[p] *= 1.-src['alpha'][i]*g[use]
            pos[p] += 1
            if j%512==0:
                self.check()
        need(np.array_equal(pos,starts+count),'forward count')
        for j,i,p,g in events(k,box,True):
            use = mask[p]
            p = p[use]
            pos[p] -= 1
            base[p] += src['alpha'][i]*g[use]*(float(src['gray'][i])-base[p])
            tail[pos[p]] = base[p]
            if j%512==0:
                self.check()
        need(np.array_equal(pos,starts) and np.array_equal(base[mask],self.image.ravel()[mask]),
             'reverse order')
        index = Index(k,self.depth,key,prefix,tail,end,self.image,mask)
        self.stats['written'] += total
        self.stats['builds'] += 1
        self.stats['max_resident'] = max(self.stats['max_resident'],total)
        self.nbytes = max(self.nbytes,index.nbytes+self.counts.nbytes)
        self.check()
        return index

    def query(self,pixel,z):
        p = checked(pixel,len(self.counts))
        finite(z)
        need((np.asarray(z)>0).all() and (self.active is None or type(self.active) is Index),'foreign index')
        self.stats['safe_queries'] += 1
        # In the frozen fallback the pixel array and cumsum(counts) are now int64;
        # every subset goes through this class's _index and Index.query.
        return _base_query(self,p,z)


# Local function globals keep science code byte-for-byte unchanged, including the order of reductions.
b = SimpleNamespace(propose=private(old.b.propose,cache=cache),
                    nominate=private(old.b.nominate,cache=cache),SOURCES=old.b.SOURCES)
_prepare = private(old.prepare,Streaming=Streaming)
_retint = private(old.retint,cache=cache)


def prepare(k,images,src,valid,check=lambda:None):
    need(np.asarray(valid).flags.c_contiguous,'non-contiguous coverage')
    s,cells = _prepare(k,images,src,valid,check)
    need(len(cells)==len(set(cells))==len(s.anchors)<=128 and type(s.index) is Streaming,'anchor range')
    return s,cells


def retint(s,src):
    k = s.index.cam
    need(type(s.index) is Streaming and len(s.anchors)<=128,'retint source')
    # Original marks are anchor indices only (-1..127); this product uses Python integers.
    need(all(type(x)==type(y)==int and 0<=x<k.width and 0<=y<k.height for x,y in s.anchors),
         'anchor indices')
    return _retint(s,src)


_execute = private(old.propose_all,b=b,retint=retint)


def propose_all(s,src,store,check,cap=CAP,height=HEIGHT,replay=None):
    need(type(s.index) is Streaming and type(cap)==int and 0<cap<=CAP,'require safe tiles')
    need(_base_init.__globals__['cache'] is _retint.__globals__['cache'] is cache and
         b.propose.__globals__['cache'] is b.nominate.__globals__['cache'] is cache
         and cache.windows is windows and cache._events is events,'dependency binding')
    def guarded(j,bank):
        for name,a in bank.items():
            if name=='ncc':
                need((np.isfinite(a)|np.isneginf(a)).all(),'invalid correlation')
            else:
                finite(a)
        store(j,bank)
    pool,tint,info = _execute(s,src,guarded,check,cap,height,replay)
    total = sum(info['legal'])
    hits = sum(a is not None for row in pool.values() for a in row)
    expected = sum((n+old.b.BATCH-1)//old.b.BATCH for n in info['legal'])+hits
    need(s.index.stats['window_rows']==total+hits and s.index.stats['safe_queries']==expected,
         'not all candidates and nominees visited the new index')
    return pool,tint,info
