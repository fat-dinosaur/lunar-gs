"""Global sandwich with rational primal/dual witnesses. Standard-library integers only."""
from fractions import Fraction
from functools import lru_cache
import json
from math import isqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
S = 10**218      # directed interval endpoints per unit
U = 10**44       # witness coordinates per grid unit
H = U//10**29    # exclusion half-width
EXPECT = {(4,False):31865916083,(4,True):21914959762,
          (8,False):58343982378,(8,True):38152829115}


def need(ok,why):
    if not ok:
        raise ArithmeticError(why)


def plus(a,b):
    return a[0]+b[0],a[1]+b[1]


def sub(a,b):
    return a[0]-b[1],a[1]-b[0]


def scale(a,n,d=1):
    need(d>0,"denominator")
    x,y = (a[0]*n,a[1]*n) if n>=0 else (a[1]*n,a[0]*n)
    return x//d,-((-y)//d)


def times(a,b):
    p = [x*y for x in a for y in b]
    return min(p)//S,-((-max(p))//S)


def constant():
    # Alternating rational bounds on Machin's formula.
    def atan(k):
        z = sum(Fraction((-1)**j,(2*j+1)*k**(2*j+1)) for j in range(165))
        return z-Fraction(1,331*k**331),z
    a,b = atan(5)
    c,d = atan(239)
    def floor_inverse(x):
        return isqrt(S*S*x.denominator//(2*x.numerator))
    return floor_inverse(16*b-4*c),floor_inverse(16*a-4*d)+1


C = constant()
HALF = (S//2,)*2
ONE = (S,)*2


@lru_cache(None)
def normal(s):
    """Enclose Phi(z), phi(z) at z = (s/U)/(3/4) using Taylor intervals."""
    if s<0:
        p,density = normal(-s)
        return sub(ONE,p),density
    n,b = 4*s,3*U
    u,v = n*n,2*b*b
    term = ONE
    pdf,cdf = (0,0),(0,0)
    i = 0
    while True:
        pdf = plus(pdf,term)
        cdf = plus(cdf,scale(term,1,2*i+1))
        i += 1
        term = scale(term,-u,v*i)
        if v*i>u and max(map(abs,term))<=S//10**78:
            # Both alternating remainders lie between zero and their first term.
            tail = min(0,term[0]),max(0,term[1])
            pdf = plus(pdf,tail)
            cdf = plus(cdf,scale(tail,1,2*i+1))
            break
        need(i<1700,"series not converged")
    P = plus(HALF,times(C,scale(cdf,n,b)))
    D = times(C,pdf)
    need(max(P[1]-P[0],D[1]-D[0])<S//10**73,"insufficient precision")
    return P,D


@lru_cache(None)
def K(t):
    return sub(normal(t+U//2)[0],normal(t-U//2)[0])


@lru_cache(None)
def F(t):
    def antiderivative(s):
        p,d = normal(s)
        return plus(scale(p,s,U),scale(d,3,4))
    return sub(antiderivative(t+U//2),antiderivative(t-U//2))


@lru_cache(None)
def target(i):
    z = Fraction(229*i,100)
    term,total = z,Fraction(0)
    for n in range(100):
        total += term
        term *= -z*z/((2*n+2)*(2*n+3))
    need(0<=z<19 and 0<=term<Fraction(1,10**80),"sine tail")
    x,y = (v*Fraction(89,20000) for v in (total,total+term))
    return (S*x.numerator)//x.denominator,-((-S*y.numerator)//y.denominator)


def mag(a):
    return max(map(abs,a))


def digits(a,n=30):
    return f"{a//S}.{(a%S)*10**n//S:0{n}d}"


def prove(case):
    m,both = case["m"],case["both"]
    starts,ii,z = case["t"],case["ii"],case["z"]
    need(type(m) is int and type(both) is bool and (m,both) in EXPECT,"case")
    need(all(type(x) is int for x in starts+ii+z) and len(ii)==len(starts)+1==len(z) and
         ii==sorted(set(ii)) and 0<=min(ii)<=max(ii)<=2*m and all(z) and starts[0]>H and
         all(b-a>2*H for a,b in zip(starts,starts[1:])),"witness dimensions")
    n = 2*m+1
    x = [(2*j+1)*U//4 for j in range(n)]
    w = [0]*n
    for i,v in zip(ii,z,strict=True):
        w[i] = v
    c = sub(F(U//2),HALF)
    need(0<c[0]<=c[1]<S//4,"vertical factor")

    def cut(t):
        out = (0,0)
        for i in ii:
            out = plus(out,scale(sub(K(t-x[i]),K(t+x[i])),w[i]))
        return out

    margin = min(scale(cut(t+side*H),-side*(-1)**k)[0]
                 for k,t in enumerate(starts) for side in (-1,1))
    need(margin>0,"sign failure")
    # At most len(ii)-1 positive zeros by the half-line determinant proof.
    # Consequently w(v) = -sgn L(v) except inside these disjoint brackets.
    r = []
    for j,b in enumerate(x):
        val = sub(ONE,scale(F(b),2))
        for k,t in enumerate(starts):
            val = plus(val,scale(sub(F(t+b),F(t-b)),2*(-1)**k))
        r.append(sub(times(c,val),target((j+1)//2)))
    upper = max(map(mag,r))
    norm = sum(map(abs,w))
    if both:
        differences = [sub(r[j],r[j+1]) for j in range(1,n,2)]
        upper = max(mag(r[0]),(max(map(mag,r[1:]+differences))+1)//2)
        norm = abs(w[0])+2*sum(max(abs(a),abs(b),abs(a+b))
                              for a,b in zip(w[1::2],w[2::2],strict=True))
    # A pointwise discrepancy of 2, |D_j|<=1 and c<1/4.
    tail = -((-len(starts)*H*sum(map(abs,w))*S)//U)
    lower = (sum(scale(v,a)[0] for v,a in zip(r,w,strict=True))-tail)//norm
    expected = EXPECT[m,both]
    need(expected*S//10**14<lower<=upper<(expected+1)*S//10**14,"reported interval")
    need(upper-lower < S//10**26,"enclosure too wide")
    return dict(m=m,goal="rho" if both else "tau",switch_count=len(starts),
                lower=digits(lower),upper=digits(upper+S//10**30-1),
                sign_margin_floor_1e50=margin*10**50//(S*sum(map(abs,w))),
                gap_ceil_1e32=-((lower-upper)*10**32//S))


if __name__=="__main__":
    cases = json.loads((HERE/"witnesses.json").read_bytes())
    need(len(cases)==4 and {(c["m"],c["both"]) for c in cases}==set(EXPECT),"roster")
    result = []
    for case in cases:
        result.append(prove(case))
        print(result[-1],flush=True)
    raw = (json.dumps(result,sort_keys=True,indent=2)+"\n").encode("ascii")
    path = HERE/"bounds.json"
    if path.exists():
        need(path.read_bytes()==raw,"bound changes")
    else:
        with path.open("xb") as f:
            f.write(raw)
