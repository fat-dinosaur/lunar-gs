"""E058. Non-recursive O-to-S transfer on six frozen development bands."""
import ctypes as ct
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer

PROPOSALS=('W','N','P','Z','G','U')
STATS=('smooth','selected','weak_back','weak_stretch','zero_back','zero_stretch','mix_count')
SCORES=('local','other','shift')
def camera_map(k,fb,tf):
    return np.ascontiguousarray(np.column_stack((k@tf[:3,:3]@np.linalg.inv(k),k@tf[:3,3]/fb)),float)

def sensor(image,valid):
    if (image.ndim!=3 or image.shape[0]!=2 or valid.shape!=image.shape or
            image.dtype!=np.float32 or valid.dtype!=bool):
        raise ValueError('rectified views')
    return np.ascontiguousarray(image),np.ascontiguousarray(valid,dtype=np.uint8)
class Transfer:
    def __init__(self,lib):
        self.dll=ct.CDLL(str(Path(lib).resolve(strict=True)))
        def arr(t,n):
            return ndpointer(dtype=t,ndim=n,flags=('C_CONTIGUOUS','ALIGNED'))
        i=ct.c_int
        a,b=arr(np.float32,3),arr(np.uint8,3)
        m=arr(np.float64,2)
        self.move=self.dll.move58
        self.move.argtypes=[i,i,m,m,a,b,arr(np.float64,3),arr(np.int64,1)]
        self.move.restype=i
        self.scorer=self.dll.score58
        self.scorer.argtypes=[i,i,i,arr(np.int32,1),arr(np.float64,1),m,ct.c_double,a,a,b,b,m]
        self.scorer.restype=i

    def project(self,other,disp,k,fb,pose):
        # pose maps donor O coordinates into the querying camera S.
        p,v=other
        if disp.shape!=p.shape[1:] or v.shape!=p.shape or p.shape[0]!=2:
            raise ValueError('donor shape')
        matrix=camera_map(k,fb,pose)
        stats=np.zeros(len(STATS),dtype=np.int64)
        out=np.empty((len(PROPOSALS),*disp.shape))
        if matrix.shape!=(3,4) or not np.isfinite(matrix).all():
            raise ValueError('mapping')
        if self.move(*disp.shape,np.ascontiguousarray(disp,float),matrix,p,v,out,stats):
            raise ValueError('splat')
        if not (((out>=64-1e-9)&(out<=367+1e-9))|(out==-1.)).all():
            raise ValueError('prediction range')
        w,n,_,_,g,u=out
        a=n>0
        for r in (g,u):
            if not (np.array_equal(a,r>0) and (r[a]<=n[a]+1e-10).all() and
                    (r[a]>=n[a]-1.-1e-10).all() and (w[a]>=n[a]).all()):
                raise ValueError('near layer')
        return out,dict(zip(STATS,map(int,stats)))

    def score(self,source,other,addr,disp,k,baseline,pose):
        p,v=source
        q,b=other
        ix=np.ascontiguousarray(addr,np.int32)
        di=np.ascontiguousarray(disp,float)
        if (p.shape!=q.shape or v.shape!=p.shape or b.shape!=p.shape or p.shape[0]!=2 or
            addr.ndim!=1 or di.shape!=ix.shape or not np.array_equal(addr,ix)):
            raise ValueError('shape')
        out=np.empty((len(ix),3))
        matrix=camera_map(k,k[0,0]*baseline,pose)
        if matrix.shape!=(3,4) or not np.isfinite(matrix).all():
            raise ValueError('mapping')
        if self.scorer(*p.shape[1:],len(ix),ix,di,matrix,baseline,p,q,v,b,out):
            raise ValueError('scores')
        if not (np.abs(out[np.isfinite(out)])<=1.+1e-9).all():
            raise ValueError('correlation')
        return out

def decisions(d0,d1,conflict,c0,evidence):
    c,d,x=evidence.T
    jump=(d1>0)&(np.abs(d1-d0)>2.)
    nearer=d1>d0
    e=jump&(c>c0+.05)
    b=jump&(c>=.8)
    k=jump&(d>=.6)
    j=e&b
    ok=j&k
    h=ok&(nearer|(conflict&(c>c0+.15)))
    return dict(E=e,B=b,K=k,J=j,D=ok,X=j&(x>=.6),M=jump,H=h,Y=ok&nearer)
