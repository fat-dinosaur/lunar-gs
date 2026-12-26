"""A posteriori continuous-band enclosure, integers only. No search/optimizer imports."""
from functools import cache
from math import comb, isqrt, prod
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
Q = 10**120
S = 10**160
M = 222
EPS = ("zero","critical","2^-10","2^-28")
RADII = (4,8,16,32,64)


def need(test,reason):
    if not test:
        raise ArithmeticError(reason)


def ceil(a,b):
    return -((-a)//b)


def budget(r,label):
    if label!="critical":
        d = {"zero":0,"2^-10":S>>10,"2^-28":S>>28}[label]
        return d,d
    q = 3*S-2*isqrt(2*S*S)
    a = b = S
    for _ in range(r):
        a = a*(q-2)//S
        b = ceil(b*q,S)
    need(0<a<b,"critical budget")
    return a,b


@cache
def power():
    # D(x)=asin(sqrt(x/2))/sqrt((x/2)*(1-x/2)).
    a,b = 1,1
    terms = [S]
    for k in range(1,M+1):
        a *= k
        b *= 2*k+1
        terms.append(a*S//b)
    return tuple(terms)


TAIL = ceil(S,2**M)
MODEL_ERROR = M+1+TAIL


def eval_scaled(poly,x,den):
    value = poly[-1]
    for a in reversed(poly[:-1]):
        value = value*x//den+a
    return value


def primal(r,z,mu,e):
    # At zero noise use exact barycentric weights. Never round a required zero.
    if e:
        need(type(mu) is list and len(mu)==len(z) and all(type(x) is int for x in mu),
             "signed weights")
        count_error = 0
    else:
        need(mu is None and len(z)==r+1,"nullspace dimension")
        den = [a*prod((a-b)*(a+b) for b in z if b!=a) for a in z]
        scale = S*max(map(abs,den))
        mu = [scale//x for x in den]
        count_error = len(z)
    norm = sum(map(abs,mu))
    need(norm>0,"empty measure")
    total = 0
    moments = [0]*r
    for a,v in zip(z,mu,strict=True):
        # f=z*D(z²)/5 is in [0,1]. Each evaluation returns S times its value.
        value = a*eval_scaled(power(),a*a,Q*Q)//(5*Q)
        total += v*value
        if e:
            u,w = 0,S
            for j in range(r):
                moments[j] += v*a*w
                u,w = w,(2*(Q*Q-a*a)*w)//(Q*Q)-u
    # Actual unnormalised objective times S. Weight errors cost <=S each.
    lower = total-norm*(MODEL_ERROR+M+1)-count_error*S
    need(lower>0,"nonpositive lower witness")
    divider = norm+count_error
    if e:
        # Recurrence roundoff is <=r² units, by |U_j| <= j+1.
        room = ceil(max(map(abs,moments)),5*Q)+norm*r*r
        divider = max(divider,ceil(room,e))
    return lower//divider,divider


def residual(p):
    # z*(D(z²)-sum p_n U_{n-1}(1-z²))/5. Keep the divisor 5 to the end.
    a = list(power())
    prev,now = [],[1]
    for y in p:
        for i,t in enumerate(now):
            a[i] -= t*y*(S//Q)
        nxt = [0]*(len(now)+1)
        for i,t in enumerate(now):
            nxt[i] += 2*t
            nxt[i+1] -= 2*t
        for i,t in enumerate(prev):
            nxt[i] -= t
        prev,now = now,nxt
    return a


@cache
def transform(j):
    # cos(theta)^(2j+1) -> coefficients of cos((2k+1)*theta), common denominator 4^M.
    return tuple(comb(2*j+1,j-k) << (2*(M-j)) for k in range(j+1))


def curvature(poly):
    c = [0]*(M+1)
    for j,a in enumerate(poly):
        for k,w in enumerate(transform(j)):
            c[k] += a*w
    return ceil(sum((2*k+1)**2*abs(x) for k,x in enumerate(c)),4**M)


def continuum(p,lower):
    poly = residual(p)
    curve = curvature(poly)
    lipschitz = sum((2*j+1)*abs(x) for j,x in enumerate(poly))
    # Nearest point in [0,pi/2]. pi²/32 < 5/16.
    n,c = 1,0
    while 1000*curve>16*n*n*lower:
        n *= 2
        c = isqrt(S*(S+c)//2)
        need(n<=2**17,"grid cap")
    peak = 0
    x,y = S,c
    for _ in range(n+1):
        z = min(S,max(0,x))
        peak = max(peak,abs(z*eval_scaled(poly,z*z,S*S)//S))
        x,y = y,2*c*y//S-x
    # Polynomial variation on the angle grid, node error and integer Horner roundoff.
    grid = ceil(5*curve,16*n*n)
    node = ceil(3*n*n*lipschitz,S)
    approximation = MODEL_ERROR+node+M+1
    return ceil(peak+grid+approximation,5),n,ceil(grid,5),ceil(approximation,5)


def verify(row):
    need(set(row)=={"r","eps","p","z","mu"},"witness fields")
    r,label,p,z = (row[k] for k in ("r","eps","p","z"))
    need(type(r) is int and r in RADII and label in EPS,"design")
    need(type(p) is list and len(p)==r and all(type(x) is int for x in p),"dual coordinates")
    need(type(z) is list and z and all(type(x) is int and 0<x<=Q for x in z)
         and len(z)==len(set(z)),"atoms")
    elo,ehi = budget(r,label)
    left,divider = primal(r,z,row["mu"],elo)
    need(left>0,"lower collapsed")
    uniform,n,grid,rounding = continuum(p,left)
    penalty = ceil(ehi*sum(map(abs,p)),Q)
    right = uniform+penalty
    need(left<=right,"incompatible bounds")
    return dict(r=r,eps=label,atoms=len(z),normalizer=str(divider) if elo else "barycentric",
                lo=str(left),hi=str(right),eps_lo=str(elo),eps_hi=str(ehi),grid_n=n,
                uniform=str(uniform),penalty=str(penalty),arc_error=str(grid),
                arithmetic_and_series_error=str(rounding),gap_ppm=ceil((right-left)*10**6,left))


def run():
    cases = json.loads((HERE/"witness.json").read_bytes())
    need([(v["r"],v["eps"]) for v in cases]==[(r,e) for r in RADII for e in EPS],"case roster")
    result = []
    for row in cases:
        rec = verify(row)
        need(rec["gap_ppm"]<=10000,"gap above registered 1 percent")
        print(rec["r"],rec["eps"],rec["grid_n"],rec["gap_ppm"],flush=True)
        result.append(rec)
    return dict(scale=str(S),witness_scale=str(Q),taylor_order=M,rows=result)


if __name__=="__main__":
    data = (json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    dest = HERE/"intervals.json"
    if dest.exists():
        need(dest.read_bytes()==data,"enclosure changed")
    else:
        with dest.open("xb") as f:
            f.write(data)
