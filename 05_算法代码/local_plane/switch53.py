"""E053 selection rules. Only photographs, their matches and support enter."""
import numpy as np

CUTS=(0,1.5,3,6,12,24,48,96,192)
ALIASES=('raw','A','photo','G','N0','N','NA','Nvalid','Nfree','Nopen',
         'C0','C','CA','Cgeo','Cwide','Ctight')
def bname(t):
    return 'B'+str(t).replace('.','p')
MODES=ALIASES+tuple(bname(v) for v in CUTS)

def quadrant_count(anchor,y,x,r):
    """Number of open quadrants occupied in the clipped (2r+1)^2 box."""
    h,w=anchor.shape
    sums=np.pad(anchor.astype('int32'),((1,0),(1,0)))
    sums=np.cumsum(sums,0,dtype='int64').cumsum(1)
    down,up=np.minimum(h,y+r+1),np.maximum(0,y-r)
    right,left=np.minimum(w,x+r+1),np.maximum(0,x-r)
    def has(a,b,c,d):
        return (sums[c,d]+sums[a,b]-sums[c,b]-sums[a,d])>0
    return sum(m.astype('uint8') for m in
        (has(up,left,y,x),has(up,x+1,y,right),has(y+1,left,down,x),has(y+1,x+1,down,right)))

class Supports:
    def __init__(self,anchor,d):
        from scipy.spatial import cKDTree
        self.xy=np.column_stack(np.nonzero(anchor))
        self.d=d[anchor]
        if len(self.xy)<17 or not np.isfinite(self.d).all():
            raise ValueError('anchor support')
        self.tree=cKDTree(self.xy)

    def nearest(self,xy):
        dist,idx=self.tree.query(xy,17,workers=1)
        tied=np.flatnonzero(dist[:,15]==dist[:,16])
        if tied.size:
            si=self.tree.query_ball_point(xy[tied],dist[tied,15]+1.e-8,workers=1)
            # Integer coordinates. Sort indices within each exact squared radius.
            k=np.repeat(np.arange(len(tied)),np.array([len(s) for s in si]))
            cand=np.concatenate(si).astype('int64')
            dd=np.sum((self.xy[cand]-xy[tied[k]])**2,axis=1)
            order=np.lexsort((cand,dd,k))
            base=np.r_[0,np.cumsum([len(s) for s in si])[:-1]]
            idx[tied,:16]=cand[order[base[:,None]+np.arange(16)]]
        # Stabilize ties inside the selected set as well as at the cutoff.
        ordered=np.lexsort((idx[:,:16],dist[:,:16]),axis=1)
        return dist[:,:16],self.d[np.take_along_axis(idx[:,:16],ordered,axis=1)]

    def counts(self,y,x,d0,d1,disagree):
        out=np.zeros((6,len(y)),dtype='uint8')
        ix=np.flatnonzero(disagree)
        for start in range(0,len(ix),16000):
            q=ix[start:start+16000]
            r,z=self.nearest(np.column_stack((y[q],x[q])))
            for i,s in enumerate((.35,.7,.175)):
                for j,d in enumerate((d0,d1)):
                    out[2*i+j,q]=np.sum(abs(d[q,None]-z)<=1.5+s*r,axis=1)
        return out

def local(candidate,small,large):
    e=large['d']-candidate
    f=small['d']-candidate
    def rho(q):
        return np.where(q['skip']==0,1-q['after']*.5,-2.)
    r5,r7=rho(small),rho(large)
    gate=(r5>=.6)&(r7>=.6)&(e*f>0)&(small['travel']<.799999)&(large['travel']<.799999)
    return e,gate,r5,r7

def evidence(a,b,reverse,coords,quadrants,counts):
    d0,m0,l0,s0,t0=a
    d1,m1,l1,s1,t1=b
    y,x=coords
    col=np.floor(x-(d0+m0)+.5).astype('int64')
    legal=(col>=0)&(col<reverse.shape[1])
    rev=reverse[y,col.clip(0,reverse.shape[1]-1)]
    seen=legal&np.isfinite(rev)
    lr=seen&(abs(d0+m0-rev)<=1.)
    return dict(d0=d0,d1=d1,m0=m0,m1=m1,g0=l0,g1=l1,
                t0=t0,t1=t1,s0=s0,s1=s1,lr=lr,seen=seen,quadrants=quadrants,
                votes=counts)

def routing(v):
    change=abs(v['d1']-v['d0'])>1.5
    lock=v['lr']&(v['t0']>=.7)
    allowed=change&~lock
    win=((v['s1']>v['s0'])&(v['t1']>v['t0'])&
         (v['s1']>=.6)&(v['t1']>=.6))
    weak=~v['lr']&(np.maximum.reduce([v[k] for k in ('t0','s0','t1','s1')])<.6)
    dark=weak&(v['quadrants']==4)
    m=allowed&(win|dark)
    def geom(i):
        votes=v['votes']
        return (votes[2*i]<=2)&(votes[2*i+1]>=8)
    c=allowed&(win|geom(0))
    none=np.zeros_like(c)
    masks=dict(raw=none,A=none,photo=~none,G=none,N=m,N0=m,NA=m,
               Nvalid=allowed&(win|(dark&v['seen'])),Nfree=allowed&(win|weak),
               Nopen=change&(win|dark),C=c,C0=c,CA=c,Cgeo=allowed&geom(0),
               Cwide=allowed&(win|geom(1)),Ctight=allowed&(win|geom(2)))
    for cut in CUTS:
        masks[bname(cut)]=abs(v['d1']-v['d0'])>cut
    return masks,dict(lock=lock,pair_gap=change,win_image=allowed&win,
                      dark_rescue=allowed&dark,unseen=~v['seen'],left_right=v['lr'],
                      support_only=allowed&geom(0)&~win)

def movement(v,m,sel):
    """Output is a residual relative to the selected base, in pixels."""
    if m in ('raw','photo','N0','C0'):
        return np.zeros_like(v['d0'])
    e=np.where(sel,v['m1'],v['m0'])
    if m in ('A','CA','NA'):
        return e
    return np.where(np.where(sel,v['g1'],v['g0']),e,0.)
