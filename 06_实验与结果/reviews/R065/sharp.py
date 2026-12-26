"""One box per full noise interval. All checks use exact rationals after rounding."""
from exact import (Q, PUBLIC, read, ETA, require, values, dot, product, defect, rowsum,
                   preconditioner, bounds, down, up, check_interval)
import json

G = Q(5,4)
HALF = Q(1,2048)
BASE = read(PUBLIC/"sharp.json")


def system(v,eps,integer=False):
    t = v[:-1]
    m = len(t)
    F, J, H = [], [], []
    for i in range(m+1):
        x = i + (Q() if integer else Q(1,2))
        b = 2*values(x)[2]-1
        a, c = [], []
        for k,y in enumerate(t):
            dk, K, L = [u-w for u,w in zip(values(y-x), values(y+x), strict=True)]
            sign = (-1)**k * 2
            b += sign*L
            a.append(sign*K)
            c.append(sign*dk)
        F.append(b if integer else b-(2*i+1)*v[-1]+(4*eps/G if i == m else 0))
        J.append(a+[-(2*i+1)])
        H.append(c+[0])
    return F, J, H


def check(v, eps, half, R, point=None):
    m = len(v)-1
    r,J,H = system(v,eps)
    C = preconditioner(J)
    E = defect(C,J)
    mu = rowsum(C)
    P = [-a for a in C[-1]]
    CH = product(C,H)
    variation = ETA*(1+R)+2*m*R**2
    L = E + mu*variation + R*rowsum(CH)
    delta = max(abs(dot(c,r))+4*half/G*abs(c[-1]) for c in C)+ETA*mu
    require(L < 1 and delta + L*R < R, m, eps, "not contractive", up(L), up(delta+L*R))
    require(min(b-a for a,b in zip([Q()]+v[:-2],v[:-1],strict=True)) > 2*R)
    require(G*(v[-1]-R) > 2*(eps+half))
    err = (E+sum(map(abs,P))*variation+R*sum(map(abs,CH[-1])))*mu/(1-L)
    margin = P[-1]-sum(map(abs,P[:-1]))-err
    require(margin > 0, m, eps, "dual split", down(margin))
    result = {"eps": str(eps), "halfwidth": str(half), "R": str(R),
              "L_upper": up(L,9), "image_radius_upper": up(delta+L*R,9),
              "multiplier_l1_error_upper": up(err,9), "split_slack_lower": down(margin,9)}
    if point:
        y,_,_ = system(v,eps,True)
        ystep = min((b-a)/2 for a,b in zip(y,y[1:]))
        for name,value,error in (("step_Y",ystep,2*m*R+ETA),("step_Z",G*v[-1],G*R),
                                 ("slope_in_epsilon",4*P[-1],4*err)):
            check_interval(value,error,point[name])
            result[name] = bounds(value,error,19)
        for item in ("L_upper","image_radius_upper","multiplier_l1_error_upper"):
            del result[item]
    return result


def from_table(pt):
    return [Q(n,10**30) for n in pt["radii_and_T_x1e30"]]


def central_box(m):
    pts = BASE[str(m)]["points"]
    endpoints = list(map(from_table, [pts[0], pts[-1]]))
    v = [(a+b)/2 for a,b in zip(*endpoints,strict=True)]
    mid = check(v, HALF, HALF, Q("0.004" if m==4 else "0.0065"))
    tests = [check(from_table(p), Q(p["epsilon"]), Q(), Q(1,10**24), p) for p in pts]
    extension = check(endpoints[-1], 2*HALF, 2*HALF, Q(".008" if m==4 else ".015"))
    span = values(m-Q(1,2))[2]+values(m+Q(1,2))[2]-1
    return {"entire": mid, "extended": extension, "points": tests,
            "sufficient_noise_for_alternation": up(G*(span+ETA)/(4*m-2),15)}


if __name__ == "__main__":
    print(json.dumps({str(m): central_box(m) for m in (4,8)},indent=2))
