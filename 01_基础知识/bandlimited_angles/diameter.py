"""One-frame certificate for the diameter of all jointly compatible shifts."""
from functools import lru_cache
import json
from math import ceil, isqrt
from operator import index
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"bandlimited_upper"))
from bounds import P, U, S, Q, alt, sqrt_above, need, lo, hi
from certificate import rational, cosh_sqrt, sinc


def root(x):
    return Q(isqrt(max(0,x)*S*S//1), S)


def upward(x, places=9):
    return downward(Q(ceil(x*10**places),10**places), places)


def downward(x, places=9):
    n = x*10**places//1
    sign = "-" if n<0 else ""
    a,b = divmod(abs(n), 10**places)
    return f"{sign}{a}.{b:0{places}d}"


@lru_cache(maxsize=4096)
def tail(b, r):
    a = 3*(1-b)*P/8
    j = max(r, ceil(1/a))
    end = min(j, r+64)
    total = sum(Q(2,2*k-1)+Q(2,2*k+1) for k in range(r+1,end+1))
    while end < j:
        z = min(j,2*end)
        total += Q(4*(z-end),2*end+1)
        end = z
    eta = P*(1-b)/4
    mult = 1 if r == 0 else Q(10**42, cosh_sqrt((eta*(r+Q(1,2)))**2, False))
    return hi(mult*(total+1/(a*a*j*j))/P)


@lru_cache(maxsize=64)
def improved_weights(b):
    a = 3*(1-b)*P/8
    end = min(ceil(2/a),128)
    total = Q(1)/(a*a*end*end)
    for j in range(1,end+1):
        y = (a*(j-Q(1,2)))**2
        total += (Q(2,2*j-1)+Q(2,2*j+1))*min(1/(1+y/3),1/y)
    paired = min(hi(total/P), tail(b,0))
    return hi(max(sinc(Q(i,64))[1]+sinc(Q(i+1,64))[1]*U*Q(i+1,64)*paired
                  for i in range(32)))


@lru_cache(maxsize=1024)
def multiplier(b, r, j):
    l,u = sinc(3*(1-b)*j/8)
    y = ((1-b)/4)**2
    square = (r+Q(1,2))**2
    x = square-j*j
    low = Q(cosh_sqrt(P*P*y*x,False), cosh_sqrt(U*U*y*square,True))
    high = Q(cosh_sqrt(U*U*y*x,True), cosh_sqrt(P*P*y*square,False))
    return lo(low*min(abs(l),abs(u))**2/j), hi(high*max(abs(l),abs(u))**2/j)


@lru_cache(maxsize=64)
def parameters(b,r,eps,coarse=False):
    need(0 < b < 1 and r >= 1 and eps >= 0)
    c = 1+tail(b,0) if coarse else improved_weights(b)
    lam = hi(alt(b*U/3, 1, True)**2)
    psi,j = min((4*eps*c*c+4*c*tail(b,r-ceil(Q(2*i,3)))+lam**(i+1),i)
                for i in range(3*r//2+1))
    weights = [multiplier(b,r,k) for k in range(1,r+1)]
    a, eta = 3*(1-b)*P/8, (1-b)*P/4
    omitted = Q(10**42,cosh_sqrt((eta*(r+Q(1,2)))**2,False))/(2*a*a*r*r)
    err = sum((u-l)+2*eps*l for l,u in weights)+omitted
    return [l*(-1)**i for i,(l,_) in enumerate(weights)], hi(err), hi(psi), j


def diameter(s, psi):
    if s <= 0:
        return Q(1)
    z = 3*U*psi/(4*s)
    if z >= alt(P/4,1,False):
        return Q(1)
    l, u = Q(0), Q(1,3)
    for _ in range(32):
        m = (l+u)/2
        if alt(3*P*m/4,1,False)>z:
            u = m
        else:
            l = m
    return u


def certify(patch, band, k, r, eps=0):
    """Assume a fixed second frame shared by all candidates.

    patch[(x,y)] supplies first-frame samples on [-k-r,k+r]^2. band=B/pi.
    Return a conservative Euclidean diameter, in cells. The trivial value is 1.
    """
    b,k,r,e = rational(band),index(k),index(r),rational(eps)
    need(k>=1)
    weights, err, psi, j = parameters(b,r,e)
    def diff(x,y,i,j):
        return sum(w*(rational(patch[x+s*i,y+s*j])-rational(patch[x-s*i,y-s*j]))
                   for s,w in enumerate(weights,start=1))
    a=c=d=Q()
    for y in range(-k,k+1):
        for x in range(-k,k+1):
            h,v = diff(x,y,1,0), diff(x,y,0,1)
            a+=h*h
            c+=h*v
            d+=v*v
    count = (2*k+1)**2
    s = root((a+d-sqrt_above((a-d)**2+4*c*c))/(2*count))
    floor = max(Q(0), s-sqrt_above(Q(2))*err)
    return {"first_frame_tensor_floor":downward(floor),
            "diameter_upper":upward(diameter(floor,psi)), "degree":j}


def demo():
    # True f = .5 + .25*(cos(pi*x/3)+cos(pi*y/3)).
    rows=[]
    e_lower=alt(U**2/32,-1,False)
    true=e_lower/(4*sqrt_above(Q(2)))
    amp=3*e_lower/(4*U)
    vals=[2,1,-1,-2,-1,1]
    for b in (Q(1,2),Q(3,4),Q(7,8)):
        for r in (8,16,32,64):
            patch={(x,y):Q(1,2)+amp*(vals[x%6]+vals[y%6])/2
                   for x in range(-1-r,r+2) for y in range(-1-r,r+2)}
            for e in (Q(1,2**10), Q(1,2**28)):
                result=certify(patch,b,1,r,e)
                _, err, psi, j = parameters(b,r,e)
                s=lo(true-2*sqrt_above(Q(2))*err-Q(1,10**19))
                uniform=diameter(s,psi)
                coarse = diameter(s,parameters(b,r,e,True)[2])
                if r == 64 or (b == Q(1,2) and r >= 16):
                    need(uniform<1)
                rows.append({"B_pi":str(b), "R":r, "eps":str(e),
                             "all_perturbations_upper":upward(uniform),
                             "per_component_error":upward(err), "coarse_upper":upward(coarse),
                             "nominal":result})
    return rows


if __name__ == "__main__":
    print(json.dumps(demo(),indent=2))
