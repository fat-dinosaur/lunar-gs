"""R193. Integer outward bounds for fixed-view relighting. Standard library only."""
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import factorial, isqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VECTORS = HERE.parents[2] / "04_月球数据/ratio_geometry/vectors.json"
S = 10**15


def need(ok, label):
    if not ok:
        raise ArithmeticError(label)


def floor(x):
    return x.numerator // x.denominator


def ceil(x):
    return -floor(-x)


class I:
    """Interval [a,b]/S. Convert decimal strings exactly, floats forbidden."""
    def __init__(self, a, b=None):
        if isinstance(a, I):
            self.a, self.b = a.a, a.b
            return
        if b is None:
            b = a
        need(not isinstance(a, float) and not isinstance(b, float), "float")
        self.a, self.b = floor(F(a)*S), ceil(F(b)*S)
        need(self.a <= self.b, "order")

    @classmethod
    def raw(cls, a, b):
        need(a <= b, "interval")
        obj = cls.__new__(cls)
        obj.a, obj.b = a, b
        return obj

    def __add__(self, z):
        z = I(z)
        return I.raw(self.a+z.a, self.b+z.b)

    __radd__ = __add__

    def __neg__(self):
        return I.raw(-self.b, -self.a)

    def __sub__(self, z):
        return self + (-I(z))

    def __rsub__(self, z):
        return -self + z

    def __mul__(self, z):
        z = I(z)
        v = (self.a*z.a, self.a*z.b, self.b*z.a, self.b*z.b)
        return I.raw(min(v)//S, -((-max(v))//S))

    __rmul__ = __mul__

    def __truediv__(self, z):
        z = I(z)
        need(z.a > 0, "denominator")
        return self*I.raw(S*S//z.b, -((-S*S)//z.a))

    def __rtruediv__(self, z):
        return I(z)/self

    def sq(self):
        lim = max(self.a*self.a, self.b*self.b)
        low = 0 if self.a <= 0 <= self.b else min(self.a*self.a, self.b*self.b)
        return I.raw(low//S, -((-lim)//S))

    def sqrt(self):
        need(self.a >= 0, "root")
        return I.raw(isqrt(self.a*S), isqrt(self.b*S)+1)

    def absmax(self):
        return I.raw(max(-self.a, self.b), max(-self.a, self.b))

    def lo(self):
        return I.raw(self.a, self.a)

    def hi(self):
        return I.raw(self.b, self.b)

    def log(self):
        # 2 atanh(t), through t^25. Natural log. No floating point.
        need(self.a > 0, "log")
        def at(x):
            t = (x-1)/(x+1)
            need(2*t.absmax().b <= S, "log range")
            y, u = I(0), t.sq()
            for n in range(25, 0, -2):
                y = 1/I(n) + u*y
            err = t.absmax()
            for _ in range(13):
                err *= u
            err = 2*err/(27*(1-u))
            return 2*t*y + I.raw(-err.b, err.b)
        return I.raw(at(self.lo()).a, at(self.hi()).b)

    def fmt(self):
        return [str(Decimal(x)/Decimal(S)) for x in (self.a, self.b)]


def hull(*xs):
    return I.raw(min(x.a for x in xs), max(x.b for x in xs))


def decay(x):
    # Alternating series for exp(-x), decreasing terms on [0,1].
    need(0 <= x.a <= x.b <= S, "decay")
    def partial(t, n):
        return sum((-t)**i / factorial(i) for i in range(n+1))
    return I(partial(F(x.b,S),19), partial(F(x.a,S),20))


def unit(v):
    root = sum(x.sq() for x in v).sqrt()
    return tuple(x/root for x in v)


def central():
    data = json.loads(VECTORS.read_text(encoding="utf8"), parse_float=Decimal)
    c, = [r["views"][0] for r in data if r["k"] == 0]
    s, v = [unit(tuple(map(I,c[k]))) for k in ("s","v")]
    j, k = [tuple(map(I, row[:2])) for row in c["J"]]
    det = -(j[0]*k[1]-j[1]*k[0])
    # Sup norm of B = inv(J[:,:2]) applied to [-1/2,1/2]^2.
    corners = [(((k[1]*x-j[1]*y)/(2*det)).sq() +
                ((k[0]*x-j[0]*y)/(2*det)).sq()).sqrt()
               for x,y in product((-1,1),repeat=2)]
    box = max(corners, key=lambda a:a.b)
    a = (v[0].sq()+v[1].sq()).sqrt()/v[2]
    need(a.b < I(".41").a and box.b < I(".50").a, "support")
    return s,v,box,a


def lamp(s, b):
    # East component -b at constant dot product with the artificial polar axis.
    _, n, z = unit((I(0),I(63),I(-77)))
    d = s[1]*n + s[2]*z
    t = (1-b.sq()-d.sq()).sqrt()
    return -b, n*d - z*t, z*d + n*t


def slope_boxes(n, cap):
    for i in range(n):
        q = cap*I(F(2*i-n,n),F(2*i+2-n,n))
        p = (cap.sq().hi()-q.sq().lo()).sqrt()
        yield I.raw(-p.b,p.b), q


def mirror_bound(s, v, cap, n):
    """Absolute LS log-ratio, using monotonicity in |s_E p|, J and e."""
    limits = []
    for p,q in slope_boxes(n,cap):
        x = (s[0]*p).absmax()
        j = (s[2]-s[1]*q).lo()
        e = (v[2]-v[0]*p-v[1]*q).hi()
        need(e.a > 0 and j.a > x.b, "strict illumination")
        val = ((j+x)*(j+e-x)/((j-x)*(j+e+x))).log()
        limits.append(val)
    return max(limits, key=lambda t:t.b)


def patch(x, rad, cap):
    # Positive east slope magnitude, north slope; absolute world distance to centre at most rad.
    low, high = x-rad, x+rad
    need(low.a > 0, "one-sided patch")
    w0, w1 = decay(high.sq()/2048), decay(low.sq()/2048)
    q = 2*w1*rad/1024
    p = I.raw((2*w0*low/1024).a, cap.b)
    return p,I.raw(-q.b,q.b)


def rel(s, v, p, q):
    """Point responses normalized by their values on a horizontal plane."""
    i = s[2]-s[0]*p-s[1]*q
    e = v[2]-v[0]*p-v[1]*q
    need(min(i.a,e.a)>0, "visible and illuminated")
    return (i/s[2]*(s[2]+v[2])/(i+e),
            i/s[2]/(1+p.sq()+q.sq()).sqrt())


def positive(s, t, v, p, q):
    ratios = {}
    for sign in (1,-1):
        a,b = rel(s,v,sign*p,q),rel(t,v,sign*p,q)
        ratios[sign] = ((b[0]/a[0]).log(), (b[1]/a[1]).log(),
                        (hull(*b)/hull(*a)).log())
    return {key: (x-y) for key,x,y in zip(("LS","Lambert","mixture"),
             ratios[1],ratios[-1], strict=True)}


def certificate():
    s,v,box,a = central()
    cap = decay(I("0.5"))/16
    need(cap.b < I(".038").a and a.b*cap.b < S*S, "contraction")
    for light in (s, v, lamp(s,I(".75"))):
        need((light[2]-cap).a>0, "all rays and sunlight")
    negative = {str(n):mirror_bound(s,v,cap,n) for n in (1,16,256)}
    need(negative["256"].b < I(".04").a, "whole field")
    rad = I("1.32")
    need((I(".50")+2*a).b < rad.a, "finite footprint")
    p,q = patch(I(32),rad,cap)
    reflected = (-s[0],s[1],s[2])
    t = lamp(s,I(".75"))
    evidence = {}
    for name, other in (("mirror",reflected),("new",t)):
        bounds = positive(s,other,v,p,q)
        evidence[name] = {k:r.fmt() for k,r in bounds.items()}
        if name=="new":
            for k,r in bounds.items():
                need(r.a > I(".08").b, k)
        else:
            need(bounds["Lambert"].a > I(".08").b, "mirror Lambert")
    return dict(scale=S, source=sha256(VECTORS.read_bytes()).hexdigest(),
                max_gradient=cap.fmt(), max_box=box.fmt(), view_ratio=a.fmt(),
                east_magnitude=p.fmt(),north=q.fmt(), original_sun=[x.fmt() for x in s],
                second_sun=[x.fmt() for x in t],
                mirror_LS_upper={k:r.fmt() for k,r in negative.items()},
                two_point_contrast=evidence)


if __name__=="__main__":
    res = json.dumps(certificate(),ensure_ascii=True,indent=2,sort_keys=True)+"\n"
    out = HERE/"bounds.json"
    if sys.argv[1:] == ["--save"]:
        with out.open("x",encoding="ascii",newline="\n") as f:
            f.write(res)
    elif sys.argv[1:]:
        raise SystemExit("Only --save is accepted")
    if out.exists():
        need(res==out.read_text(encoding="ascii"),"mismatch")
    print(res.strip())
