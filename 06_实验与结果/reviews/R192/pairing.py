"""Diagnostic only. Compare ground-index correspondences before/after a mask change."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a


def permute(points,axis):
    if axis=="east":
        pts = sorted(points,key=lambda i:(i%64,i//64))
    elif axis=="north":
        pts = sorted(points)
    else:
        raise ValueError(axis)
    n = len(pts)
    return {(v,pts[(j+n//2)%n]) for j,v in enumerate(pts)}


def pairs(data):
    out = []
    for (w,k),p in data.items():
        masks = [a.decode(g["mask"])[0] for g in p["groups"]]
        for big,small in ((0,1),(1,2),(0,2)):
            orig,sub = masks[big],masks[small]
            for axis in ("east","north"):
                x,y = permute(orig,axis),permute(sub,axis)
                both = {(i,j) for i,j in x if i in sub and j in sub}
                common = both & y
                a.require(len(common)==len(x & y),"shared directed edges")
                out.append(dict(width_m=w,k=k,outer=a.MASKS[big],inner=a.MASKS[small],axis=axis,
                                n1=len(x),n2=len(y),eligible_pair_sites=len(both),
                                shared=len(common),new=len(y)-len(common)))
    return out


if __name__=="__main__":
    a.emit({"pairing.csv":pairs(a.load())})
