"""Fixed graph surfaces observed in parallel projection. 1 m boxes in the image chart."""
import math
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import theory as t

AXES = ((-64,-44,-20,0,20,44,64),(-54,-32,-10,10,32,54))
ANCHORS = np.array([(e,n) for axis in AXES for n in axis for e in axis],float)
CAND = ("true","flat","up4","down4","up8")
MATERIAL = ("plain","sines","plus","minus")
OFFSET = np.array([0.,0.,4.,-4.,8.])
FREQ = 2*math.pi/36
GAIN = .10


def scene(j,ratio):
    phase = 2*math.pi*np.array([((5*j+1)%13)/13,((7*j*j+3*j+2)%17)/17])
    amp = .16*t.normalize(np.array(ratio,dtype=float))
    return phase,amp


def field(X,params):
    phi,A = params
    angle = FREQ*(X@t.BASIS.T)+phi
    return np.sum(np.sin(angle)*A,axis=-1)/FREQ


def footprint(n):
    if n==1:
        return np.zeros((1,2)),np.ones(1)
    u,w = np.polynomial.legendre.leggauss(n)
    xy = np.array([(i,j) for i in u for j in u])/2
    ww = np.outer(w,w).reshape(-1)/4
    return xy,ww/ww.sum()


def chart(params,n,i):
    """Return true point in the footprint of each projected candidate and the 85 heights."""
    offset,wt = footprint(n)
    h0 = field(ANCHORS,params)
    heights = h0[None,:]+OFFSET[:,None]
    heights[1] = 0
    view = t.VIEW[i]
    image = ANCHORS[None,:,:]-heights[:,:,None]*view
    rays = image[:,:,None,:]+offset[None,None,:,:]
    # X=image+v*h(X); contraction factor <= .16*||v||, including outside the sample box.
    x = rays.copy()
    for _ in range(14):
        x = rays+field(x,params)[...,None]*view
    residual = np.max(np.abs(x-view*field(x,params)[...,None]-rays))
    t.require(residual<1e-11,"inverse residual")
    return x,wt,heights,float(residual)


def radiances(params,n,i):
    x,wt,heights,residual = chart(params,n,i)
    phase,amp = params
    angle = FREQ*(x@t.BASIS.T)+phase
    sin,cos = np.sin(angle),np.cos(angle)
    p = (cos*amp)@t.BASIS
    # Normalized unshadowed Lambert and LS. Normal length cancels in LS.
    c = 1-p@t.SUN[i]
    d = 1-p@t.VIEW[i]
    t.require(np.min(c)>0 and np.min(d)>0,"lighting or visibility")
    lam = c/np.sqrt(1+np.sum(p*p,axis=-1))
    ls = c*(t.S[i,2]+t.V[i,2])/(c*t.S[i,2]+d*t.V[i,2])
    refl = np.stack((lam,ls,.5*(lam+ls)))
    albedo = np.stack((np.ones_like(c),1+.12*np.sum(sin,axis=-1),
                       1+.12*cos[...,0],1-.12*cos[...,0]))
    # An offset surface shifts each footprint rigidly. After reprojecting its
    # own anchors, all non-flat predictions have the truth's unit response.
    pred = np.repeat((refl[:,0]@wt)[:,None,:],len(CAND),axis=1)
    pred[:,1,:] = 1.
    obs = np.einsum("lfij,mfij,j->lmfi",refl,albedo,wt,optimize=False)
    return obs,pred,heights,residual


def render(params,n):
    X,Y = [radiances(params,n,i) for i in (0,1)]
    obs,pred = np.stack((X[0],Y[0]),axis=-1),np.stack((X[1],Y[1]),axis=-1)
    values = GAIN*np.stack((obs,obs/pred[:,None,:,:,:],obs/pred[[1,0,0]][:,None,:,:,:]))
    return values,X[2],max(X[3],Y[3])
