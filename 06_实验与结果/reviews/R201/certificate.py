"""Exact rational checks on the nominal decimal geometry and LS population.
Interval arithmetic here certifies model implications, not input accuracy.
"""
from fractions import Fraction as F
from math import factorial, isqrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from theory import central, emit, require

UNIT = 10**24


def down(x):
    return F((x*UNIT)//1,UNIT)


class I:
    def __init__(self,x,y=None):
        if isinstance(x,I):
            self.l,self.h = x.l,x.h
            return
        self.l = down(F(x))
        self.h = -down(-F(y if y is not None else x))
        require(self.l<=self.h,"empty interval")

    def __add__(self,other):
        v = I(other)
        return I(self.l+v.l,self.h+v.h)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.h,-self.l)

    def __sub__(self,v):
        return self+(-I(v))

    def __rsub__(self,v):
        return -self+v

    def __mul__(self,other):
        v = I(other)
        candidates = [a*b for a in (self.l,self.h) for b in (v.l,v.h)]
        return I(min(candidates),max(candidates))

    __rmul__ = __mul__

    def __truediv__(self,other):
        v = I(other)
        require(v.l*v.h>0,"division")
        return self*I(1/v.h,1/v.l)

    def sqrt(self):
        require(self.l>=0,"sqrt")
        return I(F(isqrt((self.l*UNIT**2)//1),UNIT),F(isqrt((self.h*UNIT**2)//1)+1,UNIT))

    def inside(self,x,y):
        require(F(x)<=self.l<=self.h<=F(y),f"outside [{x},{y}]")

    def display(self):
        return [str(F((self.l*10**10)//1,10**10)),str(-F((-self.h*10**10)//1,10**10))]


def atan_inv(d):
    s = sum(F((-1)**k,(2*k+1)*d**(2*k+1)) for k in range(20))
    return I(s,s+F(1,41*d**41))


PI = 16*atan_inv(5)-4*atan_inv(239)


def cosdeg(angle):
    x = PI*F(angle)/180
    x.inside(-4,4)
    term,total = I(1),I(1)
    for i in range(1,23):
        term = -term*x*x/(2*i*(2*i-1))
        total += term
    err = F(4**46,factorial(46))
    return total+I(-err,err)


def dot(x,y):
    return sum(u*v for u,v in zip(x,y,strict=True))


def norm(x):
    return dot(x,x).sqrt()


def direction_box():
    row = {k:F(str(v)) for k,v in central().items()}
    bs,gs,vs = [],[],[]
    for i,sign in ((1,-1),(2,1)):
        name = f"A{i}_"
        raw = [I(row[name+"sun_"+c]) for c in "enu"]
        s = [x/norm(raw) for x in raw]
        z = cosdeg(row[name+"em"])
        a,b = [x/norm(s[:2]) for x in s[:2]]
        q = (cosdeg(row[name+"phase"])-z*s[2])/norm(s[:2])
        p = (1-z*z-q*q).sqrt()*sign
        v = [a*q-b*p,b*q+a*p,z]
        vs.append(v)
        u = [x/s[2] for x in s[:2]]
        if i==1:
            require(norm(u).l*F(".668")>1,"support bound")
        require(norm(u).h*F(".66")<1 and norm(v[:2]).h*F(".668")<z.l,"unobstructed")
        bs.append([(s[j]+v[j])/(s[2]+v[2]) for j in (0,1)])
        gs.append([bs[-1][j]-u[j] for j in (0,1)])
    for j,key in enumerate(("A_slope_e","A_slope_n")):
        err = vs[0][j]/vs[0][2]-vs[1][j]/vs[1][2]-row[key]
        err.inside("-.00000001",".00000001")
    return gs,bs


def facets(g,b,start):
    values = []
    for j in range(3):
        phi = (start+120*j+180)%360-180
        other = (90-phi+180)%360-180
        p = [cosdeg(theta)*F(".66") for theta in (phi,other)]
        values.append([dot(u,p)/(1-dot(v,p)) for u,v in zip(g,b,strict=True)])
    avg = [sum(y)/3 for y in zip(*values,strict=True)]
    z = [[v-m for v,m in zip(row,avg,strict=True)] for row in values]
    x,y = zip(*z,strict=True)
    rho = dot(x,y)/(norm(x)*norm(y))
    require(min(norm(x).l,norm(y).l)>F(".05")*2,"RMS")
    return rho


# Central vectors are integer multiples of 1/Q. Degree n homogeneous
# polynomials in (cos,sin) stored in increasing powers of sin.
Q = 10**9
G0 = [(-250242352,-817873203),(-693568558,-786004229)]
B0 = [(529775096,463068720),(16929773,493836580)]
R = F(".668")
ERR = F(1,10**5)
N = 12


def mul(a,b):
    c = [0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            c[i+j] += x*y
    return c


def angular(p):
    n = len(p)-1
    require(n%2==0,"angular degree")
    k = n//2
    s = 0
    for j in range(k+1):
        i = k-j
        s += p[2*j]*(factorial(2*i)//factorial(i))*(factorial(2*j)//factorial(j))
    return F(s,Q**n*4**k*factorial(k))


def coefficients():
    series = [[] for _ in range(5)]
    p = [[list(u)] for u in G0]
    for i in (0,1):
        for _ in range(2*N+1):
            p[i].append(mul(p[i][-1],B0[i]))
    for n in range(N+1):
        for i in (0,1):
            series[i].append(-angular(p[i][2*n+1]))
            series[2+i].append((2*n+1)*angular(mul(p[i][0],p[i][2*n])))
        series[4].append(sum(angular(mul(p[0][j],p[1][2*n-j])) for j in range(2*n+1)))
    return series


def polynomials(series,z):
    out = []
    for co in series:
        p = I(0)
        for v in reversed(co):
            p = p*z+v
        out.append(p+I(-ERR,ERR))
    return out


def verify():
    g,b = direction_box()
    for source,center,maximum in ((g,G0,"1.1"),(b,B0,".71")):
        for x,y in zip(source,center,strict=True):
            require(norm(x).h<F(maximum) and sum(i*i for i in y)<(Q*F(maximum))**2,"norm")
            for val,coef in zip(x,y,strict=True):
                (val-F(coef,Q)).inside("-0.000000001","0.000000001")
    linear = dot(*g)/(norm(g[0])*norm(g[1]))
    linear.inside(".91059188",".91059189")
    f20,f97 = [facets(g,b,deg) for deg in (20,97)]
    f20.inside(".96311",".96313")
    f97.inside(".91146",".91147")
    z = F(".475")
    require(R*F(".71")<z,"geometric convergence")
    m = 2*N+2
    tail = F("1.21")*z**m*((m+1)-m*z)/(1-z)**2
    require(tail+F(1,10**7)<ERR,"tail budget")
    series = coefficients()
    for i in range(256):
        u,v,x,y,c = polynomials(series,I(i*R**2/256,(i+1)*R**2/256))
        for val,low,high in ((u,'.255','.31'),(v,'.199','.219'),(x,'.365','.574'),(y,'.549','.665')):
            val.inside(low,high)
        require(c.h**2<F(".936")**2*x.l*y.l and c.l>0,"uncentered correlation")
    u,v,x,y,c = polynomials(series,I(F("0.25")))
    ring = (c-u*v/4)/((x-u*u/4)*(y-v*v/4)).sqrt()
    ring.inside(".9256",".9259")
    # Any mixture of rings: A=-E X1/sqrt(E X1^2), ratio t=B/A.
    require(F(".31")**2*R**2 < F(".35")**2*F(".365"),"A")
    require(F(".199")**2*F(".365")>F(".45")**2*F(".31")**2*F(".665"),"ratio low")
    require(F(".219")**2*F(".574")<F(".255")**2*F(".549"),"ratio high")
    level,raw = F(".956"),F(".936")
    minimum = min(2*raw*t-level**2*(1+t*t) for t in (F(".45"),F(1)))
    slack = level**2-raw**2+min(0,minimum)*F(".35")**2-(1-level**2)*F(".35")**4
    require(slack>0,"centered bound")
    return dict(linear=linear.display(),cone_r_half=ring.display(),facet20=f20.display(),
                facet97=f97.display(),degree=N,bins=256,tail=float(tail),
                normalized_error=float(ERR),upper_strict=str(level),slack=str(slack))


if __name__=="__main__":
    emit({"certificate.json":verify()})
