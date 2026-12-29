"""Batched local-plane alignment on CPU, with an explicit local library path."""
from pathlib import Path
import ctypes as ct
import numpy as np
from numpy.ctypeslib import ndpointer

FIELDS=('d','sx','sy','samples','before','after','accept','clipped','skip','gain','offset',
        'attempt','travel','curvature')
class Matcher:
    def __init__(self,library):
        path=Path(library).resolve(strict=True)
        self.library=ct.CDLL(str(path))
        self.solve=self.library.match_plane
        i=ct.c_int
        f=ndpointer(dtype=np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        mask=ndpointer(dtype=np.uint8,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        pixels=ndpointer(dtype=np.int32,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
        self.solve.argtypes=[i,i,f,f,f,mask,mask,pixels,i,i,i,i,i,ct.c_double,i,f]
        self.solve.restype=i

    def fit(self,photo,initial,valid,query,geometry='P',light='C',radius=3,cubic=True,
            budget=1.6,steps=10):
        images=np.require(photo,dtype=np.float64,requirements=['A','C'])
        d=np.require(initial,dtype=np.float64,requirements=['A','C'])
        m=np.require(valid,dtype=np.uint8,requirements=['A','C'])
        roi=np.asarray(query)
        if (images.ndim!=3 or len(images)!=2 or m.shape!=images.shape or
            d.shape!=images.shape[1:] or roi.shape!=d.shape or roi.dtype!=bool or
            d.size>2**31-1 or d.size<1 or not np.isfinite(images).all()):
            raise ValueError('check stereo images, valid mask, initial disparity and bool query')
        if (not isinstance(radius,int) or not isinstance(steps,int)
            or radius not in range(1,10) or steps not in range(101) or
            not np.isfinite(budget) or not 0<budget<=10 or not isinstance(cubic,bool)):
            raise ValueError('parameters')
        g=('P','D','U').index(geometry)
        l=('F','B','C').index(light)
        inds=np.flatnonzero(roi).astype('int32')
        out=np.empty((len(inds),len(FIELDS)),dtype=np.float64)
        status=self.solve(*d.shape,*images,d,*m,inds,len(inds),radius,g,l,int(cubic),budget,steps,out)
        if status:
            raise ValueError(f'fit returned code {status}')
        if not np.isfinite(out).all():
            raise ArithmeticError('nonfinite fit')
        return {k:out[:,j] for j,k in enumerate(FIELDS)}
