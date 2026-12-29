"""Experiment-independent camera-space ellipsoids. Distances and signed depths in metres."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

KEYS=('xyz','scale','quat','alpha','gray','id','parent','born')


@dataclass(frozen=True)
class Rig:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    base: float

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or min(
                self.width,self.height,self.fx,self.fy,self.base)<=0:
            raise ValueError('bad camera')

    def project(self,x):
        return x[:,:2]/x[:,2:]*[self.fx,self.fy]+[self.cx,self.cy]

    def inverse(self,uv,d):
        z=self.fx*self.base/d
        return np.column_stack(((uv-[self.cx,self.cy])/[self.fx,self.fy]*z[:,None],z))


def validate(d):
    n=len(d['xyz'])
    if n<1:
        raise ValueError('empty field')
    for k,shape in zip(KEYS,[(n,3),(n,3),(n,4)]+[(n,)]*5,strict=True):
        if d[k].shape!=shape or not np.isfinite(d[k]).all():
            raise ValueError('invalid '+k)
    if min(d['scale'].min(),d['xyz'][:,2].min())<=0:
        raise ValueError('positive scales and depth required')
    if not np.allclose(np.linalg.norm(d['quat'],axis=1),1.,rtol=0.,atol=2.e-6):
        raise ValueError('unit quaternion required')
    for k in ('alpha','gray'):
        if d[k].min()<0 or d[k].max()>1:
            raise ValueError('range error '+k)
    for k in KEYS[5:]:
        if not np.issubdtype(d[k].dtype,np.signedinteger):
            raise ValueError('signed integer required '+k)
    if (len(np.unique(d['id']))!=n or d['id'].min()<0 or d['born'].min()<0 or
            np.any(d['parent']>=d['id']) or d['parent'].min() < -1):
        raise ValueError('lineage')
    return n


def read(path):
    with np.load(path,allow_pickle=False) as f:
        field={k:f[k] for k in KEYS}
    validate(field)
    return field


def matrices(q):
    return Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()


def covariance(q,s):
    a=matrices(q)*s[:,None,:]
    return a@a.transpose(0,2,1)


def create(k,d,a,stride=3):
    """Back-project stereo roots and estimate full oriented support from the neighbours.

    Uses disparities at the local pixel grid, not a stored depth map. The
    right-view support is restricted to points in front of both cameras.
    """
    if d.shape!=a.shape or d.shape!=(k.height,k.width) or stride<1:
        raise ValueError('grid')
    y,x=np.mgrid[1:k.height:stride,1:k.width:stride]
    ok=np.isfinite(d[y,x]) & (x-d[y,x]>=0) & (d[y,x]>0)
    y,x=y[ok],x[ok]
    d0=d[y,x].astype(float)
    uv=np.stack([x,y],1)
    xyz=k.inverse(uv,d0)
    p=np.pad(d,2,constant_values=np.nan)
    xx,xy,yy,xz,yz,v,n=np.zeros((7,len(d0)))
    for i in range(-2,3):
        for j in range(-2,3):
            diff=p[y+2+j,x+2+i]-d0
            g=(np.abs(diff)<=1.5).astype(float)
            u=np.where(g,diff,0.)
            xx+=g*i*i
            xy+=g*i*j
            yy+=g*j*j
            xz+=u*i
            yz+=u*j
            v+=u*u
            n+=g
    xx+=2.
    yy+=2.
    det=xx*yy-xy*xy
    grad=np.column_stack(((yy*xz-xy*yz)/det,(xx*yz-xy*xz)/det))
    # Limit the tangent tilt for a seed; freely train the resulting quaternion.
    px=xyz[:,2]/k.fx
    tilt=grad*k.fx/d0[:,None]
    tilt*=np.minimum(1.,1.4/np.maximum(1.e-12,np.linalg.norm(tilt,axis=1)))[:,None]
    ray=xyz/xyz[:,2:]
    tx=[1.,0.,0.]-tilt[:,0:1]*ray
    ty=[0.,k.fx/k.fy,0.]-tilt[:,1:]*ray
    unit=lambda a:a/np.linalg.norm(a,axis=1,keepdims=True)
    e1=unit(tx)
    e3=unit(np.cross(tx,ty))
    e2=unit(np.cross(e3,e1))
    R=np.stack([e1,e2,e3],axis=2)
    q=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
    shape=np.column_stack((.57*np.linalg.norm(tx,axis=1),.53*np.linalg.norm(ty,axis=1),
                           .21+.15*np.sqrt(v/n).clip(0,1)))
    m=len(y)
    data=dict(xyz=xyz,scale=stride*px[:,None]*shape,quat=q,gray=a[y,x].clip(.002,.998),
              alpha=np.full(m,.65),id=np.arange(m,dtype=np.int64),parent=np.full(m,-1,np.int64),
              born=np.zeros(m,np.int64))
    validate(data)
    return data


def split_np(x,s,q,axis):
    """Centres and scales for the equal-mass moment-preserving binary split."""
    idx=np.arange(len(axis))
    half=.5*(matrices(q)[idx,:,axis]*s[idx,axis,None])
    shrink=s.copy()
    shrink[idx,axis]*=np.sqrt(.75)
    return np.stack([x-half,x+half],1),shrink
