"""Necessary correlation bounds for any common subset between two published masks.
No cyclically shifted control is additive under restriction. Frozen decimal input only.
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a

SCALE = 10**8


def scatter(g,key):
    n = g["mask"]["n"]
    a1,a2,b = g["moments"][key][:3]
    return tuple(n*F(t) for t in (a1,a2,b))


def det(A):
    return A[0]*A[1]-A[2]**2


def root_down(x):
    # Guaranteed lower bound on sqrt(x) by integer square root.
    scale = 10**24
    return F(isqrt((x.numerator*scale**2)//x.denominator),scale)


def corr_certificates(L,U):
    delta = tuple(u-l for l,u in zip(L,U,strict=True))
    dd = det(delta)
    a.require(L[0]>0 and L[1]>0 and det(L)>0 and delta[0]>=0 and delta[1]>=0
              and dd>=0 and L[2]>0 and U[2]>0,"outside certificate assumptions")
    lo_a,lo_b = [root_down(x*y) for x,y,_ in (L,U)]
    # One fixed positive d suffices for a nonnegative lower bound.
    d = root_down(root_down(L[1]*U[1]/(L[0]*U[0])))
    a.require(d>0,"scale")
    def safe(t,upper):
        x = F(t,SCALE)
        if upper:
            if t<0:
                return False
            z1,z2 = 2*(x*lo_a-L[2]),2*(x*lo_b-U[2])
        elif x<=0:
            z1,z2 = 2*(L[2]-x*lo_a),2*(U[2]-x*lo_b)
        else:
            z1,z2 = [2*z-x*(u*d+v/d) for u,v,z in (L,U)]
        return z1>=0 and z2>=0 and z1*z2>=(1-x*x)*dd

    def find(upper):
        yes,no = (SCALE,0) if upper else (-SCALE,SCALE)
        if not safe(yes,upper):
            return yes  # trivial Pearson bound
        while abs(yes-no)>1:
            mid = (yes+no)//2
            if safe(mid,upper):
                yes = mid
            else:
                no = mid
        a.require(safe(yes,upper),"bound")
        return yes
    return find(False),find(True)


def outward(total,n,lower):
    return (total//n if lower else -((-total)//n))/SCALE


def compute(data):
    rows = []
    aggregate = {}
    for w,inner,outer in ((128,1,0),(128,2,1),(64,1,0)):
        title = f"{w}_{a.MASKS[inner]}_{a.MASKS[outer]}"
        ix = []
        for k in a.K:
            l,u = [data[w,k]["groups"][j] for j in (inner,outer)]
            n,nmax = l["mask"]["n"],u["mask"]["n"]
            row = dict(width_m=w,k=k,inner=l["tag"],outer=u["tag"],n=n,nmax=nmax)
            valid = True
            always = True
            for model in "TF":
                endpoints = []
                for tag in a.PH:
                    key = model+tag
                    L,U = scatter(l,key),scatter(u,key)
                    valid &= a.coverage(n,min(l["mask"]["quadrants"])) and min(L[:2])>=n*F(9,10**6)
                    always &= min(L[:2])>=nmax*F(9,10**6)
                    lo,hi = corr_certificates(L,U)
                    row[key+"_lo"],row[key+"_hi"] = lo/SCALE,hi/SCALE
                    endpoints.append((lo,hi))
                row[model+"_lo_ticks"] = min(x[0] for x in endpoints)
                row[model+"_hi_ticks"] = min(x[1] for x in endpoints)
            row["valid_inner"] = int(valid)
            row["sufficient_for_all"] = int(valid and always)
            low = row["T_lo_ticks"]-row["F_hi_ticks"]
            high = row["T_hi_ticks"]-row["F_lo_ticks"]
            row.update(lower=low/SCALE,upper=high/SCALE)
            if valid:
                ix.append((low,high,always))
            rows.append(row)
        aggregate[title] = dict(n=len(ix),lower=outward(sum(x[0] for x in ix),len(ix),True),
                                 upper=outward(sum(x[1] for x in ix),len(ix),False),
                                 sufficient=sum(x[2] for x in ix),
                                 spans_zero=sum(x[0]<=0<=x[1] for x in ix))
    return {"moments.csv":rows,"bounds.json":aggregate}


if __name__=="__main__":
    a.emit(compute(a.load()))
