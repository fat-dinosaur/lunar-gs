"""R212. Outward-rounded fixed point and the normalized decimal directions."""
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
VECTORS = BASE.parents[2]/"04_月球数据/ratio_geometry/vectors.json"
SOURCE = "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44"
S = 10**24


def need(test,msg):
    if not test:
        raise ArithmeticError(msg)


def number(n):
    return ("-" if n<0 else "")+str(abs(n)//S)+"."+str(abs(n)%S).zfill(24)


class I:
    __slots__ = ("l","h")

    def __init__(self,x,y=None):
        if isinstance(x,int) and y is None:
            self.l = self.h = S*x
        elif isinstance(x,I):
            self.l,self.h = x.l,x.h
        else:
            need(not isinstance(x,float) and not isinstance(y,float),"decimal constants only")
            self.l = int((Fraction(x)*S)//1)
            self.h = -int((-Fraction(y if y is not None else x)*S)//1)
        need(self.l<=self.h,"endpoints")

    @classmethod
    def raw(cls,l,h):
        need(l<=h,"reversal")
        z = object.__new__(cls)
        z.l,z.h = l,h
        return z

    def __neg__(self):
        return I.raw(-self.h,-self.l)

    def __add__(self,x):
        x = I(x)
        return I.raw(self.l+x.l,self.h+x.h)

    __radd__ = __add__

    def __sub__(self,x):
        return self+(-I(x))

    def __rsub__(self,x):
        return I(x)+(-self)

    def __mul__(self,x):
        x = I(x)
        p = self.l*x.l,self.h*x.h,self.h*x.l,self.l*x.h
        return I.raw(min(p)//S,-((-max(p))//S))

    __rmul__ = __mul__

    def __truediv__(self,x):
        x = I(x)
        need(x.l*x.h>0,"division by zero")
        return self*I.raw(S*S//x.h,-((-S*S)//x.l))

    def __rtruediv__(self,x):
        return I(x)/self

    def __abs__(self):
        return I.raw(0 if self.l*self.h<=0 else min(abs(self.l),abs(self.h)),
                     max(abs(self.l),abs(self.h)))

    def sq(self):
        return abs(self)*abs(self)

    def sqrt(self):
        need(self.l>=0,"sqrt")
        a,b = isqrt(self.l*S),isqrt(self.h*S)
        return I.raw(a,b+(b*b<self.h*S))

    def pair(self):
        return [number(self.l),number(self.h)]


def exp_pos(x):
    """Taylor through 28, tail begins at term 29. 0 <= x <= 2."""
    x = I(x)
    need(0<=x.l<=x.h<=2*S,"exp domain")
    term = total = I(1)
    for k in range(1,29):
        term = term*x/k
        total += term
    tail = (term*x/29)/(1-x/30)
    return I.raw(total.l,total.h+tail.h)


R = 1/(16*exp_pos(".5"))


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def norm(x):
    return sum(v.sq() for v in x).sqrt()


def unit(x):
    q = norm(x)
    return tuple(v/q for v in x)


def add(x,y):
    return tuple(a+b for a,b in zip(x,y,strict=True))


def mul(c,x):
    return tuple(c*v for v in x)


def sub(x,y):
    return add(x,mul(-1,y))


def tang(x):
    return x[0]/x[2],x[1]/x[2]


class Beam:
    def __init__(self,s,v):
        self.s,self.v = s,v
        self.a,self.b,self.w = tang(v),tang(s),tang(add(s,v))
        self.g,self.D = sub(self.w,self.b),s[2]+v[2]

    def check(self):
        need(min(self.s[2].l,self.v[2].l)>R.h,"sun/view")
        for v in (self.a,self.b,self.w):
            need((norm(v)*R).h<S,"direction bound")


def central():
    raw = VECTORS.read_bytes().replace(b"\r\n",b"\n")
    need(sha256(raw).hexdigest()==SOURCE,"direction source")
    items, = [row["views"] for row in json.loads(raw,parse_float=Decimal) if row["k"]==0]
    beams = tuple(Beam(*(unit(tuple(map(I,row[key]))) for key in ("s","v"))) for row in items)
    need(len(beams)==2,"original beams")
    for beam in beams:
        beam.check()
    return beams


ONE,TWO = central()


def third(u,sign):
    need(sign in (-1,1),"sign")
    # 63 t_N - 77 t_U = 63 s1_N - 77 s1_U and t_E < 0.
    north = ONE.s[1]+(u-ONE.s[2])*77/63
    east = -(1-north.sq()-u.sq()).sqrt()
    need(east.h<0,"arc")
    v = unit((I(0),sign*I(".45"),I(1)))
    beam = Beam((east,north,u),v)
    beam.check()
    return beam


def emit(payload):
    need(sys.argv[1:] in ([],["--create"]),"no arguments or --create")
    create = len(sys.argv)>1
    if create:
        need(not any((BASE/name).exists() for name in payload),"refuse overwrite")
    for name,obj in payload.items():
        text = obj if isinstance(obj,str) else json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n"
        path = BASE/name
        if create:
            with path.open("x",encoding="utf-8",newline="") as out:
                out.write(text)
        else:
            need(path.read_text(encoding="utf-8")==text,"different archive "+name)
        print(name,sha256(text.encode()).hexdigest()[:16])
