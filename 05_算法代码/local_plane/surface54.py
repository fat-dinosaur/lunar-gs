"""Reference implementation and native wrapper for the image-only E054 fits."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer

FIELDS=('t','s','h','loss','neff','shape','shrink','t_shrunk','v00','v01','v02',
        'v11','v12','v22','code','n','beta','wald','proxy','h00')
ARMS=('I','A','B')
XY=np.indices((7,7))[::-1].reshape(2,-1).T.astype(float)-3
def ess(w):
    return w.sum()**2/(w@w)
def equalize(energy,goal):
    if goal<=1 or goal>=len(energy):
        raise ValueError('invalid sample count')
    a,b=0.,1.
    for _ in range(24):
        if ess(np.exp(-b*energy))<=goal:
            break
        b*=2
    else:
        raise ValueError('support cannot achieve that effective size')
    for _ in range(64):
        x=.5*(a+b)
        if ess(np.exp(-x*energy))>goal:
            a=x
        else:
            b=x
    return .5*(a+b)

@lru_cache(maxsize=1)
def bank():
    P=[np.eye(2)/1.8**2]
    weights=[np.exp(-.5*np.sum(XY*XY,axis=1)/1.8**2)]
    goal=ess(weights[0])
    for theta in np.arange(4)*np.pi/4:
        c,s=np.cos(theta),np.sin(theta)
        v=np.array([[c,-s],[s,c]])
        p=v@np.diag([1./(2.5**2),1.])@v.T
        loss=.5*np.einsum('ij,ij->i',XY@p,XY)
        scale=equalize(loss,goal)
        P.append(scale*p)
        weights.append(np.exp(-scale*loss))
    w,p=np.array(weights),np.array(P)
    w.setflags(write=False)
    p.setflags(write=False)
    return w,p

class Fitter:
    def __init__(self,lib):
        self.lib=ct.CDLL(str(Path(lib).resolve(strict=True)))
        self.fit54=self.lib.fit_surface54
        i=ct.c_int
        fp=ndpointer(dtype='float64',ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        mask=ndpointer(dtype='uint8',ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        pix=ndpointer(dtype='int32',ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
        self.fit54.argtypes=[i,i,fp,fp,fp,mask,mask,pix,i,fp,fp]
        self.fit54.restype=i

    def fit(self,photo,d,valid,active):
        images=np.require(photo,dtype='float64',requirements=['A','C'])
        disp=np.require(d,dtype='float64',requirements=['A','C'])
        ok=np.require(valid,dtype='uint8',requirements=['A','C'])
        if not (disp.ndim==2 and disp.size<2**31 and active.dtype==bool and
                disp.shape==active.shape and images.shape==ok.shape==(2,*disp.shape) and
                np.isfinite(images).all()):
            raise ValueError('inputs')
        q=np.flatnonzero(active).astype('int32')
        out=np.empty((len(q),3*len(FIELDS)))
        code=self.fit54(*disp.shape,*images,disp,*ok,q,len(q),bank()[0],out)
        if code or not np.isfinite(out).all():
            raise ValueError(f'fit error {code} or non-finite output')
        out=out.reshape(len(q),3,len(FIELDS))
        if (np.sum(abs(out[:,:,:3]),axis=-1)>.80000001).any():
            raise ArithmeticError('out of bounds')
        if (np.sum(abs(out[:,:,1:3]),axis=-1)*out[:,:,6]+abs(out[:,:,7])>.80000001).any():
            raise ArithmeticError('shrunk fit out of bounds')
        return out
