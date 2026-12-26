"""Certified finite-window costs via fixed-point intervals. Python 3.12 stdlib only."""
from __future__ import annotations

import csv
import json
import math
import sys
from fractions import Fraction as F
from io import StringIO
from pathlib import Path

BITS = 176
S = 1 << BITS
PREC = 27
TARGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
SPECS = ("0.5", "0.75", "0.875")


def need(cond, what):
    if not cond:
        raise ValueError(what)


class I:
    """Interval [a/S,b/S] with directed integer operations."""

    __slots__ = ("a","b")

    def __init__(self, a, b):
        need(type(a) is int and type(b) is int and a<=b, "interval endpoints")
        self.a, self.b = a, b

    @classmethod
    def get(cls,x):
        if isinstance(x,I):
            return x
        need(type(x) in (int,F), "rational or interval required")
        p,q=x.numerator*S,x.denominator
        return cls(p//q,-(-p//q))

    def __neg__(self):
        return I(-self.b,-self.a)

    def __add__(self,t):
        t=I.get(t)
        return I(self.a+t.a,self.b+t.b)

    __radd__=__add__

    def __sub__(self,t):
        return self+(-I.get(t))

    def __rsub__(self,t):
        return (-self)+t

    def __mul__(self,t):
        if type(t) is int and t>=0:
            return I(self.a*t,self.b*t)
        t=I.get(t)
        p=(self.a*t.a,self.a*t.b,self.b*t.a,self.b*t.b)
        return I(min(p)>>BITS,-((-max(p))>>BITS))

    __rmul__=__mul__

    def __truediv__(self,t):
        if type(t) is int and t>0:
            return I(self.a//t,-(-self.b//t))
        t=I.get(t)
        need(t.a>0,"positive divisor")
        return self*I((S*S)//t.b,-(-(S*S)//t.a))

    def __rtruediv__(self,t):
        return I.get(t)/self

    def sqrt(self):
        need(self.a>=0,"square root of negative")
        u=math.isqrt(self.b*S)
        return I(math.isqrt(self.a*S),u+(u*u<self.b*S))

    def bounds(self):
        scale=10**PREC
        lo,hi=self.a*scale//S,-(-self.b*scale//S)
        need(hi-lo<=2,"width > 2 final units")
        def dec(n):
            return ("-" if n<0 else "")+str(abs(n)//scale)+"."+str(abs(n)%scale).zfill(PREC)
        return dec(lo),dec(hi)


def log_unit(z):
    """log z = 2 atanh r, for z in [1,2]."""
    need(S<=z.a<=z.b<=2*S,"dyadic log reduction")
    r=(z-1)/(z+1)
    y=r*r
    v=r
    p=I.get(0)
    for j in range(64):
        p+=v*2/(2*j+1)
        v=v*y
    return p+I(0,(2*v/129/(1-y)).b)


LOG2=log_unit(I.get(2))


def small_log(x):
    n=0
    while x.b<S:
        x=x*2
        n+=1
    return log_unit(x)-n*LOG2


def euler():
    """Euler--Maclaurin for H_1024, using a bound with B_20."""
    n=1024
    h=sum((F(1,j) for j in range(1,n+1)), F())
    b=(F(1,6),-F(1,30),F(1,42),-F(1,30),F(5,66),
       -F(691,2730),F(7,6),-F(3617,510),F(43867,798),-F(174611,330))
    corr=sum((v/(2*j*n**(2*j)) for j,v in enumerate(b,1)),F())
    t=I.get(abs(b[-1])/(20*n**20)).b
    return I.get(h-F(1,2*n)+corr)-10*LOG2+I(-t,t)


EULER=euler()


def spectral(h,n):
    """q^k J_k, using scaled Legendre coefficients and their positive differences."""
    q=(1-h)/(1+h)
    length=1-h*h
    q2=q*q
    p=[I.get(1)]
    diff=I.get(0)
    for k in range(n):
        diff=((1-q2)*p[k]+2*k*q2*diff)/(2*k+2)
        p.append(p[-1]-diff)
        need(diff.a>0 and p[-1].a>0,"Legendre recursion")
    v=[I.get(0)]+[p[j]+q*p[j-1] for j in range(1,n+1)]
    return [I.get(1)]+[length*(v[k+1]-q2*v[k-1])/(4*q) for k in range(1,n)]


def scaled_c(h,n):
    """c_k/q^k via Beta moments. Bound the signed tail before integration."""
    q=(1-h)/(1+h)
    length=1-h*h
    f=2*q/length
    one=I.get(1)
    t=one
    psum=one
    power=one
    terms=[]
    while power.b>1<<12:
        j=len(terms)+1
        terms.append(power*psum if j%2 else -power*psum)
        t=-t*q*(2*j-1)/(2*j)
        psum+=t
        power=power*q
        need(psum.a>0 and j<2000,"alternating expansion")
    err=(2*power/(1-q)).b
    beta=[I.get(2)]
    for k in range(n+len(terms)):
        beta.append(beta[-1]*(2*k+2)/(2*k+3))
    # Beta moments are positive. Contract pairs exactly before one outward rounding.
    coeff=[(v.a,v.b,0 if v.a>=0 else 1) for v in terms]
    need(all(a>=0 or b<=0 for a,b,_ in coeff),"coefficient straddles zero")
    box=[(v.a,v.b) for v in beta]
    out=[]
    for k in range(n):
        low=high=0
        for j,(a,b,t) in enumerate(coeff):
            row=box[k+j]
            low+=a*row[t]
            high+=b*row[1-t]
        v=I((low>>BITS)-err,-((-high)>>BITS)+err)
        out.append(f*(2 if k else 1)*v)
    return out,len(terms)


def compute(n=4096):
    need(n in TARGETS,"use a listed radius")
    here=Path(__file__).resolve().parent
    audit=here.parents[1]/"06_实验与结果/reviews/R073/audit.json"
    ref={(r["B/pi"],r["R"]):r for r in json.loads(audit.read_text(encoding="utf-8"))}
    h0=I.get(F(1,2)).sqrt()
    h1=((1-h0)/2).sqrt()
    h2=((1-((1+h0)/2).sqrt())/2).sqrt()
    out=[]
    matched=0
    for band,h in zip(SPECS,(h0,h1,h2)):
        j=spectral(h,n)
        c,m=scaled_c(h,n)
        kappa=EULER-small_log(h)
        alpha=(1-2*h+3*h*h)/(4*h)
        total=I.get(0)
        for k in range(1,n+1):
            total+=c[k-1]*j[k-1]
            if k not in TARGETS:
                continue
            z=total-(k.bit_length()-1)*LOG2
            rem=k*k*(z-kappa-alpha/k)
            row={"B_over_pi":band,"R":k,"terms":m}
            for key,v in [("cost",total),("cost_minus_log",z),("kappa",kappa),
                          ("first",alpha),("scaled_remainder",rem)]:
                row[key+"_lo"],row[key+"_hi"]=v.bounds()
            if 4<=k<=64:
                old=ref[band,k]
                for key,v in (("kappa_raw",z),("A_corrected_residue_x_R2",rem)):
                    check=I.get(F(old[key]))-v
                    need(max(abs(check.a),abs(check.b))*10**10<S,"R073 cross-check")
                matched+=1
            out.append(row)
    need(matched==3*sum(4<=k<=64 and k<=n for k in TARGETS),"missing audit")
    buf=StringIO()
    writer=csv.DictWriter(buf,list(out[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    return buf.getvalue().encode(),out


if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    path=folder/"weights.csv"
    need(sys.argv[1:] in ([],["--write"]),"only optional --write")
    data,rows=compute()
    if sys.argv[1:] and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    need(data==path.read_bytes(),"table differs")
    print(len(rows),"certified enclosures, width <= 2e-27")
    for r in rows:
        if r["R"] in (4,64,4096):
            print(r["B_over_pi"],r["R"],r["terms"],r["cost_lo"][:14],r["scaled_remainder_lo"][:14])
