"""Second proof route. No inference/solver imports; full Cartesian shape values, no random scenes."""
from itertools import product
from fractions import Fraction as F
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def require(x):
    if not np.all(x):
        raise ValueError("independent proof failed")


def masks():
    # Explicit scan rather than a vector-radius mask.
    disks, rings = [], []
    for i,j in product(range(14,19),repeat=2):
        pts = [(x-i,y-j) for y in range(33) for x in range(33)]
        disks.append([k for k,(x,y) in enumerate(pts) if x*x+y*y<=4])
        rings.append([k for k,(x,y) in enumerate(pts) if 13<=max(abs(x),abs(y))<=14])
    return np.array(disks),np.array(rings)


def full_catalogue():
    """Each batch consists of the two metrics, two caps, three S and 49 offsets."""
    ix,ox = masks()
    xy = np.array([(x,y) for y in range(33) for x in range(33)])
    shift = np.array(list(product(range(-3,4),repeat=2)))
    sr = np.array([4,5,6])[None,:,None,None]
    def dist(d):
        sq = (d*d).sum(-1)
        r = np.sqrt(sq).astype(np.int32)
        require((r*r<=sq)&((r+1)**2>sq))
        return np.stack([r,abs(d).max(-1)])
    anchors = np.arange(16,1089,33)[:,None]
    ends = anchors + np.array([-12,-8,-4,4,8,12])
    count = 0
    results = {}
    for i,(x,y) in enumerate(product(range(14,19),repeat=2)):
        main = dist(xy-[x,y])[:,None,None,None,:]
        sub = dist(xy-[x,y]-shift[:,None,:])[::-1]
        sat = np.maximum(sr-sub[:,None,:,:],0)[:,None,:,:,:]
        cap = np.array([2,3])[None,:,None,None,None]
        for R,w in product(range(11,14),range(10,13)):
            p = np.maximum(R-np.maximum(main,cap),0)
            v = (w*p+(14-w)*sat).reshape(-1,1089).astype(np.int32)
            count += len(v)
            require(v.shape==(588,1089))
            require(v[:,ox[i]]==0)
            require(abs(np.diff(v.reshape(-1,33,33),axis=-1))<=14)
            for left,right,delta in [(535,553,16-x),(247,841,16-y)]:
                base = w*(R-9)
                bias = v[:,[left,right]] - [base+w*delta,base-w*delta]
                require(bias>=0)
                require(bias[:,0]<=(14-w)*max(0,delta))
                require(bias[:,1]<=(14-w)*max(0,-delta))
                mag = abs(v[:,left]-v[:,right])
                total = v[:,left]+v[:,right]
                low,high = [(0,0),(20,26),(40,52)][abs(delta)]
                require((mag>=low)&(mag<=high))
                require(np.sign(v[:,left]-v[:,right])==np.sign(delta))
                low,high = [(40,52),(60,76),(80,100)][R-11]
                require((total>=low)&(total<=high))
            pairs = (v[:,ends]-v[:,anchors]).reshape(len(v),198)
            inner = v[:,ix].sum(-1,dtype=np.int32)
            outer = v[:,ox].sum(-1,dtype=np.int32)
            values = np.column_stack([v,pairs,216*inner-13*outer])
            results[i,R,w] = (values.min(0),values.max(0))
    require(count==132300)
    return results


def maxima(records,p):
    """Iterative relaxation directly on the rows. Post-fixpoint plus induction proves optimality."""
    mins,maxs=zip(*records.values())
    a,b = np.min(mins,axis=0),np.max(maxs,axis=0)
    v = a[:1089].reshape(33,33).copy()
    l = np.maximum(a[1089:-25],0).reshape(33,6)
    h = np.maximum(-b[1089:-25],0).reshape(33,6)
    cols = [4,8,12,20,24,28]
    for _ in range(34):
        old = v.copy()
        v[:,1:] = np.minimum(v[:,1:],old[:,:-1]+16-p)
        v[:,:-1] = np.minimum(v[:,:-1],old[:,1:]+16+p)
        v[:,cols] = np.minimum(v[:,cols],old[:,[16]]+l)
        v[:,16] = np.minimum(v[:,16],(old[:,cols]+h).min(axis=1))
        if np.array_equal(v,old):
            break
    else:
        raise ValueError("no shortest-path closure")
    require((v>=0)&(v<=176))
    ix,ox = masks()
    keep = {i for i,_,_ in records}
    require(v.ravel()[ox[list(keep)]]==0)
    value = 216*v.ravel()[ix].sum(-1)-13*v.ravel()[ox].sum(-1)
    ratio = min(F(int(value[i]),int(pair[1][-25+i])) for (i,r,w),pair in records.items())
    return v,str(ratio)


def branches(records,table):
    for name,slopes in table.items():
        def inside(i,r):
            x,y = divmod(i,5)
            x,y = x+14,y+14
            if name=="sign":
                return True
            if name.startswith("("):
                return name==f"({x},{y})"
            z = dict(x=x,y=y,R=r)[name[0]]
            if name[1]=="<":
                return z<=int(name[3:])
            if name[1]==">":
                return z>=int(name[3:])
            return z==int(name[2:])
        subset = {k:v for k,v in records.items() if inside(k[0],k[1])}
        for p,expected in slopes.items():
            v,ratio = maxima(subset,int(p))
            require(ratio==expected["ratio"])
            require(int(v.sum())==expected["abs_sum_ticks"])
            require(int(np.count_nonzero(v))==expected["moves"])
            require(int(abs(v[:,4:29:4]-v[:,16,None]).sum())==expected["pair_sum_ticks"])
    return len(table)*4
