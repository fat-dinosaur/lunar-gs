"""E052 local proposals and conditional depth projection. No file or reference input."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from numpy.ctypeslib import ndpointer
PACKAGE=Path(__file__).resolve().parents[1]/'terrain_splat/src'
sys.path.insert(0,str(PACKAGE))
from terrain_splat.protection import clip_suggestion

NAMES=('t','s','h','loss','edge','k','q','stable','n','neff')
MODES=('A','B','C','D','H','Q','K','S','U','V','R')

class Limited:
    def __init__(self,library):
        self.lib=ct.CDLL(str(Path(library).resolve(strict=True)))
        self.fit=self.lib.fit52
        i=ct.c_int
        f=ndpointer(dtype=np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        mask=ndpointer(dtype=np.uint8,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        pixels=ndpointer(dtype=np.int32,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
        self.fit.argtypes=[i,i,f,f,f,mask,mask,pixels,i,i,i,f]
        self.fit.restype=i

    def patch(self,photo,initial,valid,query,rule,radius=3):
        x=np.require(photo,dtype=np.float64,requirements=['A','C'])
        d=np.require(initial,dtype=np.float64,requirements=['A','C'])
        m=np.require(valid,dtype=np.uint8,requirements=['A','C'])
        roi=np.asarray(query)
        if (x.ndim!=3 or len(x)!=2 or m.shape!=x.shape or x.shape[1:]!=d.shape or
            d.size<1 or d.size>2**31-1 or roi.shape!=d.shape or roi.dtype!=bool or
            not np.isfinite(x).all() or not isinstance(radius,int) or radius not in range(1,10)):
            raise ValueError('inputs')
        ix=np.flatnonzero(roi).astype(np.int32)
        a=np.empty((len(ix),len(NAMES)),np.float64)
        status=self.fit(*d.shape,*x,d,*m,ix,len(ix),radius,('A','B','C','D').index(rule),a)
        if status or not np.isfinite(a).all():
            raise ValueError(f'invalid patch run {status}')
        return {k:a[:,j] for j,k in enumerate(NAMES)}

def eligible(r):
    return (r['stable']>0)&(r['edge']==0)&(r['loss']<=.8)

def project(d,fb,large,small=None,expand=True):
    use=[large] if small is None else [large,small]
    ok=np.logical_and.reduce([eligible(q) for q in use])
    l=np.minimum.reduce([q['t']-int(expand)*q['q'] for q in use])
    h=np.maximum.reduce([q['t']+int(expand)*q['q'] for q in use])
    ok&=(d+l>0)
    dl=d+np.where(ok,l,0)
    dh=d+np.where(ok,h,0)
    low,high=fb/dh,fb/dl
    b=fb/d
    new=clip_suggestion(b,low,high,fb/(d+large['t']))
    step=np.where((new==b)|~ok,0.,fb/new-d)
    # Eliminate floating sign noise in the exact no-motion case.
    step=np.where((l<=0)&(h>=0),0.,step)
    if np.any(np.abs(step)>abs(large['t'])+1.e-9):
        raise ArithmeticError('unexpected projection')
    return step,low,high,ok

def assemble(d,fb,fits,seed):
    b=fits['B']
    r={m:fits[m]['t'] for m in 'ABCD'}
    r['H']=np.where(b['edge']==0,b['t'],0.)
    r['Q']=b['t']*.25
    r['K']=np.zeros_like(d)
    for name,small,expand in (('S',fits['small'],True),('U',None,True),('V',fits['small'],False)):
        t,lo,hi,ok=project(d,fb,b,small,expand)
        r[name]=t
        r[name+'_lo']=lo
        r[name+'_hi']=hi
        r[name+'_ok']=ok
    movable=np.flatnonzero(b['t']!=0)
    count=int(np.count_nonzero(r['S']))
    chosen=np.random.default_rng(seed).choice(movable,count,replace=False)
    r['R']=np.zeros_like(d)
    r['R'][chosen]=b['t'][chosen]
    for m in 'ABCD':
        for k in ('s','h','edge','n','loss','k','q'):
            r[m+'_'+k]=fits[m][k].astype(np.float32)
    if count!=np.count_nonzero(r['R']) or any(np.max(abs(r[m]),initial=0)>.80000001 for m in MODES):
        raise ArithmeticError('sham count or bound')
    return r
