"""E054 readout of calibrated, finite-footprint surface Gaussians."""
from pathlib import Path
import sys
import numpy as np
from surface54 import bank,ARMS
SRC=Path(__file__).resolve().parents[1]/'terrain_splat'/'src'
sys.path.insert(1,str(SRC))
from terrain_splat.surfel import lift,intersect

READS=('P','Q','M','T','V','W','S','L')
EXTRAS=('ASc','ASe','ASu','ASp')
MODES=('raw',)+tuple(a+m for a in ARMS for m in READS)+EXTRAS

def plane(d,f,shrink):
    z=d+f[:,7 if shrink else 0]
    g=f[:,1:3]/3.
    if shrink:
        g=g*f[:,6,None]
    return z,g

def atlas(active,offset=0):
    idx=np.full(active.shape,-1,int)
    idx[active]=np.arange(active.sum())+offset
    return idx

def actual_geometry(orig,info,active,top,cam):
    y,x=np.nonzero(active)
    d,g=plane(orig[active],info,True)
    p=bank()[1][info[:,5].astype(int)]
    surf=lift(np.stack([x,y+top],axis=-1),d,g,p,**cam)
    # The stored covariance is symmetric. Store only the six upper entries.
    return dict(mean=surf.xyz,normal=surf.normal,
                cov=surf.covariance[:,*np.triu_indices(3)])

def reads(d,fit,active,query):
    """Return disparities only on query. Original board indices are implicit."""
    if (active.shape!=query.shape or active.shape!=d.shape or
        np.any(query&~active) or fit.shape!=(int(active.sum()),3,20)):
        raise ValueError('coverage')
    w,h=d.shape[1],d.shape[0]
    ind=atlas(active)
    y,x=np.nonzero(query)
    selfidx=ind[y,x]
    count=len(y)
    base=d[active]
    P=bank()[1]
    original=base[selfidx]
    pred={'raw':original}
    edges=[]
    for b in (-1,0,1):
        for a in (-1,0,1):
            ny=y-b
            nx=x-a
            ok=(ny>=0)&(ny<h)&(nx>=0)&(nx<w)
            src=ind[ny.clip(0,h-1),nx.clip(0,w-1)]
            live=np.flatnonzero(ok&(src>=0))
            edges.append((a,b,live,src[live]))
    for i,name in enumerate(ARMS):
        f=fit[:,i]
        # B is a bilateral estimator; use the circular primitive on readout.
        shape=(f[:,5].astype(int) if name=='A' else np.zeros(len(f),int))
        c,g=plane(base,f,False)
        adj,sg=plane(base,f,True)
        pred[name+'P']=c[selfidx]
        pred[name+'Q']=adj[selfidx]
        labels=['M','T','V','W','S']+(['c','e','u','p'] if name=='A' else [])
        paired={m:np.zeros((2,count)) for m in labels}
        def add(m,j,value,weight):
            paired[m][0,j]+=weight*value
            paired[m][1,j]+=weight
        for dx,dy,j,q in edges:
            if not len(j):
                continue
            offset=np.array([dx,dy])
            precision=P[shape[q]]
            dp,k=intersect(offset,c[q],g[q],precision)
            sp,ks=intersect(offset,adj[q],sg[q],precision)
            # Frozen original differential, also when the plane is shrunk.
            # Not a posterior or the variance after a nonlinear transformation.
            u,v=dx/3.,dy/3.
            var=(f[q,8]+2*u*f[q,9]+2*v*f[q,10]+u*u*f[q,11]+
                 2*u*v*f[q,12]+v*v*f[q,13])
            if np.any(var< -1.e-5):
                raise ArithmeticError('covariance proxy')
            power=1./(.01+np.maximum(var,0.))
            add('M',j,c[q],k)
            add('T',j,dp,k)
            add('V',j,dp,k*power)
            add('W',j,sp,ks)
            add('S',j,sp,ks*power)
            if name=='A':
                # Force a circular shape; keep depth, slopes and response.
                _,circ=intersect(offset,adj[q],sg[q],P[0])
                add('c',j,sp,circ*power)
                add('e',j,sp,np.exp(-.5*np.einsum('i,kij,j->k',offset,precision,offset))*power)
                add('u',j,sp,np.ones_like(ks))
                add('p',j,adj[q],ks*power)
        for m,(num,weight) in paired.items():
            if not (weight>0).all():
                raise ArithmeticError('uncovered query')
            pred[name+('S' if m.islower() else '')+m]=num/weight
        pred[name+'L']=np.clip(pred[name+'S'],original-.8,original+.8)
    if set(pred)!=set(MODES) or not all(np.isfinite(x).all() and (x>0).all() for x in pred.values()):
        raise ArithmeticError('invalid output')
    return pred
