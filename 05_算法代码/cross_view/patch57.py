"""E057. Project all depth hypotheses, preserve missing states, compare image samples."""
import ctypes as ct
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer

FIELDS=('D','F','V','I','X','C_m2')
STATES=('absent','behind','outside','invalid','missing','rough','occluded','agree','conflict')
POOLS=('T','P')

class Match:
    def __init__(self,lib):
        self.dll=ct.CDLL(str(Path(lib).resolve(strict=True)))
        f=self.dll.patch57
        def arr(t,n):
            return ndpointer(dtype=t,ndim=n,flags=('C_CONTIGUOUS','ALIGNED'))
        i=ct.c_int
        f.argtypes=[i,i,i]+[arr(np.float32,2)]*2+[arr(np.uint8,2)]*2+[arr(np.float64,4),arr(np.float64,3)]
        f.restype=i
        self.f=f

    def evaluate(self,a,b,ma,mb,maps):
        if len(a.shape)!=2 or not (a.shape==b.shape==ma.shape==mb.shape):
            raise ValueError('invalid images')
        if maps.shape!=(len(maps),2,2,8) or not np.isfinite(maps).all():
            raise ValueError('invalid projection')
        out=np.empty((len(maps),2,len(FIELDS)))
        if len(maps) and self.f(*a.shape,len(maps),a,b,ma,mb,np.ascontiguousarray(maps),out):
            raise ValueError('native call')
        ok=np.isfinite(out[:,:,:5])
        if not (np.abs(out[:,:,:5][ok])<=1+1e-9).all():
            raise ValueError('correlation outside unit interval')
        return out

def at_image(p,k,rotation):
    """(u,v) + J s/(1 + p dot s), for physical offsets s along source X and Y."""
    h=p@k.T
    z=h[:,2]
    uv=h[:,:2]/z[:,None]
    b=k@rotation[:,:2]
    j=(b[None,:2,:]-uv[:,:,None]*b[2])/z[:,None,None]
    return np.column_stack((uv,j.reshape(-1,4),b[2]/z[:,None]))

def project(rays,disp,k,fb,pose,valid,other):
    """Predicted geometry. An occlusion label is a veto, never a ground truth label."""
    h,w=other.shape
    n=len(rays)
    st=np.zeros(n,dtype=np.uint8)
    dm=np.full(n,np.nan)
    charts=np.full((n,2,8),np.nan)
    ids=np.flatnonzero(disp>0)
    src=rays[ids]*(fb/disp[ids,None])
    rot=pose[:3,:3]
    dst=src@rot.T+pose[:3,3]
    st[ids]=1
    keep=dst[:,2]>0
    ids,src,dst=ids[keep],src[keep],dst[keep]
    st[ids]=2
    u,v=(dst@k[:2].T/dst[:,2,None]).T
    dd=fb/dst[:,2]
    ur=u-dd
    keep=(v>=0)&(v<=h-1)&(u<=w-1)&(ur>=0)
    ids=ids[keep]
    x,y,xr=[np.floor(p[keep]+.5).astype(int) for p in (u,v,ur)]
    st[ids]=3
    ok=valid[0,y,x]&valid[1,y,xr]
    ids=ids[ok]
    charts[ids,0]=at_image(src[keep][ok],k,np.eye(3))
    charts[ids,1]=at_image(dst[keep][ok],k,rot)
    x,y,ds=x[ok],y[ok],dd[keep][ok]
    st[ids]=4
    interior=(x>0)&(y>0)&(x<w-1)&(y<h-1)
    ids,x,y,ds=[s[interior] for s in (ids,x,y,ds)]
    delta=np.array([other[y+j,x+i] for j in (-1,0,1) for i in (-1,0,1)])
    finite=np.isfinite(delta).all(axis=0)
    st[ids[finite]]=5
    clean=finite&(np.ptp(delta,axis=0)<=2.)
    idx=ids[clean]
    dm[idx]=ds[clean]-delta[4,clean]
    st[idx]=np.where(dm[idx]<-2.,6,np.where(dm[idx]>2.,8,7))
    return st,dm,charts

def candidates(d,photo,peaks):
    ok=(peaks>0)&(abs(peaks-d[:,None])>2.)
    alt=np.where(ok[:,0],peaks[:,0],np.where(ok[:,1],peaks[:,1],-1.))
    return np.column_stack((d,alt,np.where(abs(d-photo)>2.,photo,-1.)))

def predict(engine,ids,top,peak,source,target,k,fb,pose,step=24576):
    a,ma,d,photo=source
    b,mb,other=target
    y,x=np.divmod(ids,a.shape[1])
    y=y+top
    src=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(k).T
    dd=candidates(d[y,x],photo[y,x],peak)
    st=np.zeros_like(dd,dtype=np.uint8)
    delta=np.full_like(dd,np.nan)
    measures=np.full((len(ids),2,2,len(FIELDS)),np.nan)
    for i in range(0,len(ids),step):
        s=slice(i,i+step)
        g=[]
        for j in range(3):
            st[s,j],delta[s,j],c=project(src[s],dd[s,j],k,fb,pose,mb,other)
            g.append(c)
        for j in (1,2):
            visible=(st[s,0]>=4)&(st[s,j]>=4)
            maps=np.stack((g[0][visible],g[j][visible]),axis=1)
            measures[s,j-1][visible]=engine.evaluate(a,b,ma,mb[0].view('uint8'),maps)
    return dict(ids=ids,d=dd,state=st,delta=delta,evidence=measures)

def decisions(g0,g1,ev):
    eligible=(g0>=7)&(g1>=7)
    geom=(g0==8)&(g1==7)
    m=ev[:,1,:5]-ev[:,0,:5]
    available=np.isfinite(m)
    shared=eligible&available.all(1)
    moves={'raw':np.zeros(len(ev),bool),'G':geom}
    for j,code in enumerate(FIELDS[:5]):
        new=m[:,j]>=.05
        moves[code]=eligible&new
        if j==0:
            moves['T0']=new
            moves['HD']=geom&(m[:,j]>-.05)
        if j==1:
            moves['H']=geom&(m[:,j]>-.05)
            moves['HF']=geom&new
    return moves,m,available,eligible,shared
