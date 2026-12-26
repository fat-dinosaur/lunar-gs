"""One explicit bounded nonperiodic field with the same Y,Z as the periodic example."""
from exact import (Q, ETA, require, values, dot, defect, rowsum, preconditioner, bounds, up)
from flow import square
import json


def singleton(m):
    s0,s1 = map(Q,square())
    S = (s0+s1)/2
    ids = list(range(-m,m+1))
    def L(j):
        return values(Q(2*j+1,2))[2]-values(Q(2*j-1,2))[2]
    P = [[L(i-j) for j in ids] for i in ids]
    C = preconditioner(P)
    norm = rowsum(C)
    require(defect(C,P)+norm*ETA < Q(1,2))
    rhs = [(-1)**i*S/2 if i >= 0 else (-1)**(-i)*S/2 for i in ids]
    w = [dot(r,rhs) for r in C]
    res = max(abs(dot(row,w)-v) for row,v in zip(P,rhs,strict=True))
    require(max(map(abs,w)) < Q(1,2))
    err = 2*norm*(res+ETA+(s1-s0))
    rad = max(map(abs,w))+err
    require(rad < Q(".455" if m==4 else ".497"))
    return {"m":m,"max_abs_weight_upper":up(rad,22),
            "weights_from_zero_to_m":[bounds(z,err,22) for z in w[m:]]}


if __name__ == "__main__":
    print(json.dumps([singleton(m) for m in (4,8)],indent=2))
