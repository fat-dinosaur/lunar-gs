"""Calibrated stereo image matching with two candidate disparities per location."""
import ctypes as ct
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer

COLUMNS=('d','slope','sum','ties','available')
PEAKS=('small','large_diverse','large','small_second')
MODES=('C','Z','T','X')
LOW,HIGH=64,367
OFFSET=24

class Search:
    def __init__(self,lib):
        self.library=ct.CDLL(str(Path(lib).resolve(strict=True)))
        f=self.library.search56
        def arg(t,n):
            return ndpointer(dtype=t,ndim=n,flags=('C_CONTIGUOUS','ALIGNED'))
        i=ct.c_int
        f.argtypes=[i,i,i,i,i,arg(np.int32,1),arg(np.float64,3),arg(np.uint8,3),
                    i,arg(np.int32,3),arg(np.int32,3)]
        f.restype=i
        self.execute=f
    def run(self,pixels,valid,indices,low=LOW,high=HIGH,binary=False):
        p=np.require(pixels,dtype=np.float64,requirements=['A','C'])
        ok=np.require(valid,dtype=np.uint8,requirements=['A','C'])
        if (p.shape!=ok.shape or p.ndim!=3 or len(p)!=2 or
            not np.isfinite(p).all() or np.any((p<0)|(p>1)) or
            np.any((ok!=0)&(ok!=1))):
            raise ValueError('image')
        h,w=p.shape[1]-4,p.shape[2]
        ids=np.asarray(indices)
        if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or
                (ids<0).any() or (ids>=h*w).any() or not len(ids)):
            raise ValueError('address')
        ids=np.require(ids,dtype=np.int32,requirements=['A','C'])
        a=np.empty((len(ids),4,5),dtype=np.int32)
        b=np.empty_like(a)
        err=self.execute(h,w,low,high,len(ids),ids,p,ok,int(binary),a,b)
        if err:
            raise ValueError('native code '+str(err))
        return (a,) if binary else (a,b)

def crop(pixels,valid,top,shift):
    s=np.arange(top-2,top+98,dtype=int)
    if s.min()<0 or (s+shift).max()>=pixels.shape[1]:
        raise ValueError('missing rows')
    def window(p):
        return np.stack([p[0,s],p[1,s+shift]])
    return window(pixels),window(valid)

def proposals(engine,pixels,valid,top,ids):
    actual=crop(pixels,valid,top,0)
    wrong=crop(pixels,valid,top,OFFSET)
    c,=engine.run(*actual,ids,binary=True)
    z,t=engine.run(*actual,ids)
    xz,x=engine.run(*wrong,ids)
    return dict(C=c,Z=z,T=t,X=x,XZ=xz)
