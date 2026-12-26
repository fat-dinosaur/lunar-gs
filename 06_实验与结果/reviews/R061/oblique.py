"""Analytic interval checks, then an independent complex-mode test at 115 decimal digits."""
from fractions import Fraction as Q
import json
from math import factorial
from pathlib import Path

import mpmath as mp


def need(ok,why):
    if not ok:
        raise ArithmeticError(why)


def constants():
    lo,hi = Q(314159,100000),Q(314160,100000)
    sin = lambda x,n:sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(n+1))
    exp = lambda x:sum((-x)**j/factorial(j) for j in range(32))
    need(Q(".58")<sin(lo/5,3) and sin(hi/5,4)<Q(".59"),"sine")
    def H(n):
        x = hi*n/5
        return exp(9*x*x/32)*sin(2*lo/5,7)*2/x
    need(H(4)>Q(".12") and H(6)>Q(".009"),"transfer")
    a,b,c = Q("2.236"),Q("1.415"),Q("3.163")
    need(a*a<5 and b*b>2 and c*c>10,"roots")
    bound = 2*lo*a-5*(2*hi)**2/64
    need(bound>Q("10.95"),"least singular value")
    def size(k):
        return b*(4*hi/5*c+b*k*Q(".59"))/Q("10.95")
    need(size(3)<Q("1.36") and size(1)<Q("1.14"),"inverse amplitudes")
    total = Q(".00018")*(Q("4.5")/Q(".12")**2+Q("2.5")/(Q(".12")*Q(".009")))
    need(total<Q(".473") and 1+9*Q(".59")**2/1024<Q("1.0031"),"radiance and tensor")
    return dict(transfer_lower=[float(H(4)),float(H(6))],matrix_lower=float(bound),
                alias_upper=[float(size(3)),float(size(1))],radiance_bound=str(total))


mp.mp.dps = 115
q = 4*mp.pi/5
p = 2*mp.pi-q
a = mp.mpf(".00018")
v,u = (1,2),(-2,1)
dot = lambda x,y: x[0]*y[0]+x[1]*y[1]
exp = lambda z:mp.exp(1j*z)
H = lambda x:mp.exp(-9*x*x/32)*mp.sinc(x/2)


def original(t):
    # All three coefficients at once. Remove the common zeroth-order value
    # and divide the phase increments by t before solving.
    modes = []
    for s in (1,-1):
        k = [(q,s*q),(-p,s*q),(q,-s*p)]
        matrix = mp.matrix([[1]*3]+[[mp.expm1(1j*t*dot(d,w))/t for w in k] for d in (v,u)])
        slope = 1j*(1+2*s)*mp.sin(q)
        c = mp.lu_solve(matrix,mp.matrix([a,a*slope,a*slope]))
        modes.extend(zip(k,c,strict=True))
    return modes


def bounded(t):
    # Two shifted one-dimensional aliases, symmetric at the second-frame samples.
    modes = []
    for j,(r,h) in enumerate(((3*t/2,t/2),(t/2,-3*t/2))):
        b = mp.sin(p*r)/(mp.sin(q*r)+mp.sin(p*r))
        for z,mass in ((q,b),(-p,1-b)):
            modes.append(((z,0) if j==0 else (0,z),mp.mpf(".0003")*mass*exp(z*h)))
    return modes


def ridge(t):
    # A single scene for all t. Pick its amplitude by a global transfer budget.
    f = [2*mp.pi/5,4*mp.pi/5]
    c = 1/(4*sum(1/abs(H(w)*H(3*w)) for w in f))
    return [((-w,3*w),c) for w in f]


def tensor(g):
    xx = sum(x*x for x,y in g)
    yy = sum(y*y for x,y in g)
    xy = sum(x*y for x,y in g)
    hi = (xx+yy+mp.sqrt((xx-yy)**2+4*xy**2))/2
    lo = (xx*yy-xy**2)/hi
    return mp.sqrt(lo/len(g)),hi/lo


def scene(make,t):
    modes = make(t)
    amp = sum(abs(c/(H(k[0])*H(k[1]))) for k,c in modes)
    need(amp<.5,"range")
    grid = [(i,j) for i in range(5) for j in range(5)]
    def sample(d):
        packed = [(k,c*exp(t*dot(k,d))) for k,c in modes]
        levels,grad = {},[]
        for i in range(-1,6):
            for j in range(-1,6):
                terms = [(k,m*exp(dot(k,(i,j)))) for k,m in packed]
                levels[i,j] = mp.mpf(".5")+sum(z.real for k,z in terms)
                if (i,j) in grid:
                    grad.append(tuple(-sum(k[h]*z.imag for k,z in terms) for h in range(2)))
        dc = [((levels[i+1,j]-levels[i-1,j])/2,(levels[i,j+1]-levels[i,j-1])/2) for i,j in grid]
        return [levels[k] for k in grid],dc,grad
    y,dc,grad = sample((0,0))
    z,d1,g1 = sample(v)
    z2,_,g2 = sample(u)
    need(max(abs(x-b) for x,b in zip(z,z2))<mp.mpf("1e-105"),"world separation")
    dy = [b-x for x,b in zip(y,z)]
    rms = mp.sqrt(sum(x*x for x in dy)/25)
    need(rms>mp.mpf("1e-90"),"identical frames")
    discrete = list(map(tensor,(dc,d1)))
    data = dict(t=float(t),amplitude=float(amp),disc_min=float(min(x[0] for x in discrete)),
                disc_cond=float(max(x[1] for x in discrete)),rms=float(rms))
    if make==ridge:
        need(all(abs(dot(g,(3,1)))<mp.mpf("1e-101") for g in grad+g1+g2),"ridge direction")
        need(all(abs(z-1)<mp.mpf("1e-95") for _,z in discrete),"ridge conditioning")
        return data
    truth = list(map(tensor,(grad,g1,g2)))
    need(data["disc_min"]>.0001044 and data["disc_cond"]<1.0031,"discrete tensor")
    data.update(true_min_over_t=[float(x/t) for x,k in truth],true_cond=[float(k) for x,k in truth])
    if make==original:
        M = mp.matrix(dc)
        fit = mp.lu_solve(M.T*M,M.T*mp.matrix(dy))
        need(max(abs(z-t*dot(g,v)) for z,g in zip(dy,dc))<mp.mpf("1e-105") and
             max(abs(guess/t-goal) for guess,goal in zip(fit,v))<mp.mpf("1e-75"),"LS")
        need(max(x for x,k in truth)<=2*t,"continuous bound")
    else:
        need(all(8<k<10 for x,k in truth),"bounded example")
    return data


if __name__=="__main__":
    out = dict(constants=constants())
    for f,exponents in [(original,[5,6,11,21,42,80]),(bounded,[7,9,16,32,80]),(ridge,[5,10,80])]:
        out[f.__name__] = [scene(f,mp.mpf(2)**(-k)) for k in exponents]
        print(f.__name__,out[f.__name__][0],out[f.__name__][-1])
    body = (json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("ascii")
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        need(target.read_bytes()==body,"unexpected diagnostic difference")
    else:
        with target.open("xb") as stream:
            stream.write(body)
