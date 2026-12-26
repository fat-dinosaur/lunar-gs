"""Fixed, affine-annihilating, spatially local linear contrasts."""
from functools import lru_cache
import numpy as np
from guarded_detail.operators import E,S,SIZE,N
from blind_linear_risk import bank

LOCAL=("disc","lap","col","wide")


@lru_cache(None)
def material(name):
    if name not in LOCAL:
        return bank.bank(name)
    radius=21. if name in ("wide","col") else 15.
    i,j=np.where(np.hypot(E,S)<=radius)
    rows=np.arange(len(i))
    z=np.zeros((len(i),*SIZE))
    z[rows,i,j]=1.
    if name=="disc":
        for a in range(-3,4):
            for b in range(-3,4):
                z[rows,i+a,j+b]-=1./49
    elif name in ("lap","wide"):
        for a,b in [(0,1),(0,-1),(1,0),(-1,0)]:
            z[rows,i+a,j+b]-=.25
    elif name=="col":
        z[rows,i,j-1]-=.5
        z[rows,i,j+1]-=.5
    w=z.reshape(len(i),N*N)
    sign=np.ones(len(i))
    ev,sq=bank.compress(w,sign)
    for item in (w,sign,ev,sq):
        item.flags.writeable=False
    return w,sign,ev,sq


def build(y,names):
    direction=[]
    for name in names:
        w,sign,_,_=material(name)
        direction.append(((w@y.ravel())*sign)@w)
    return np.asarray(direction).reshape(-1,*SIZE)
