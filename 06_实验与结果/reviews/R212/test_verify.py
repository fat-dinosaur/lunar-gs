"""Regression and independent floating-point substitutions. Proofs are in the interval scripts."""
from decimal import Decimal, localcontext
from fractions import Fraction
import csv
import json
import math
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from interval import I,S,VECTORS,exp_pos
from orbit import log1m


def load(name):
    return json.loads((BASE/name).read_bytes())


def dot(x,y):
    return math.fsum(i*j for i,j in zip(x,y,strict=True))


def step(x,t,d):
    return tuple(i+t*j for i,j in zip(x,d,strict=True))


def unit(x):
    return tuple(i/math.hypot(*x) for i in x)


def camera(v):
    return v[0]/v[2],v[1]/v[2]


def height(x):
    return 2*math.exp(-dot(x,x)/2048)


def slope(x):
    return tuple(-xi*height(x)/1024 for xi in x)


def ray(x,view):
    return step(x,-height(x),camera(view[1]))


def hit(u,view):
    a = camera(view[1])
    lo,hi = 0.,2.
    for _ in range(52):
        h = (lo+hi)/2
        if h<height(step(u,h,a)):
            lo = h
        else:
            hi = h
    return step(u,(lo+hi)/2,a)


def response(view,p,A=0.,B=1.):
    s,v = view
    normal = unit((-p[0],-p[1],1))
    iv,ev = dot(normal,s),dot(normal,v)
    return A*iv+B*iv/(iv+ev)


ZERO = (0.,0.)
PAIR, = [x["views"] for x in json.loads(VECTORS.read_bytes()) if x["k"]==0]
OLD = [(unit(b["s"]),unit(b["v"])) for b in PAIR]


def triple(t,sign):
    s = OLD[0][0]
    n = (63*s[1]-77*s[2]+77*t)/63
    return OLD+[((-math.sqrt(1-n*n-t*t),n,t),unit((0,.45*sign,1.)))]


def D(view):
    return view[0][2]+view[1][2]


def quadratic(H,u):
    return dot(tuple(dot(row,u) for row in H),u)/2048


def ell(view):
    return response(view,ZERO)


class Audit(unittest.TestCase):
    def test_intervals(self):
        def inside(box,value):
            self.assertLessEqual(Fraction(box.l,S),value)
            self.assertGreaterEqual(Fraction(box.h,S),value)
        for x in map(Fraction,("-7/3","-1/7","0","5/13","15/8")):
            for y in map(Fraction,("-3/5","1/11")):
                inside(I(x)/I(y),x/y)
                inside(I(x)*I(y),x*y)
            inside(I(x).sq().sqrt(),abs(x))
        with localcontext() as dc:
            dc.prec = 60
            for x in map(Decimal,("0",".00017",".5","1.2","2")):
                inside(exp_pos(x),Fraction(x.exp()))
            for x in map(Decimal,("-.101","-.03","0",".01",".14")):
                inside(log1m(I(x)),Fraction((1-x).ln()))
        with self.assertRaises(ArithmeticError):
            I(1)/I(-1,2)
        with self.assertRaises(ArithmeticError):
            exp_pos("2.01")
        with self.assertRaises(ArithmeticError):
            I(.3)

    def test_closed_support(self):
        with (BASE/"cells.csv").open(encoding="utf-8",newline="") as f:
            rows = list(csv.DictReader(f))
        data = load("orbit.json")
        def check(segments,start,end):
            self.assertEqual(Decimal(segments[0][0]),Decimal(start))
            self.assertEqual(Decimal(segments[-1][1]),Decimal(end))
            for l,r,*_ in segments:
                self.assertLess(Decimal(l),Decimal(r))
            for a,b in zip(segments,segments[1:]):
                self.assertEqual(Decimal(a[1]),Decimal(b[0]))
        for sign in ("1","-1"):
            mixed = [r for r in rows if r["sign"]==sign]
            pure = [r for r in mixed if int(r["pure_verified"])]
            check([(r["left"],r["right"]) for r in mixed],".35",".58")
            check([(r["left"],r["right"]) for r in pure],".562",".58")
            self.assertTrue(all(Decimal(r["mixed_upper"])<Decimal(".037") for r in mixed))
            self.assertTrue(all(Decimal(r["residual_upper"])<Decimal(".0394") for r in pure))
            lo,hi = data[sign]["low_cells"],data[sign]["high_cells"]
            check(lo,".35",".42")
            check(hi,".47",".58")
            self.assertTrue(all(Decimal(r[2])>Decimal(".04") for r in lo))
            self.assertTrue(all(Decimal(r[2])<Decimal(".04") for r in hi))

    def test_raw_radiance(self):
        H = [[float(b[0]) for b in row] for row in load("certificate.json")["H"]]
        F = lambda u: quadratic(H,u)
        angles = [k*math.pi/8 for k in range(16)]
        points = [(r*math.cos(a),r*math.sin(a)) for a in angles for r in (8,32,48,62)]+[ZERO]
        t0 = D(OLD[0])-unit((0,.45,1))[2]
        for sign in (1,-1):
            for t in (.35,.42,.5,.562,t0-1e-7,t0,t0+1e-7,.578,.58):
                views = triple(t,sign)
                first,_,last = views
                delta = math.log(D(first)/D(last))
                if t==t0:
                    self.assertEqual(delta,0.)
                for pure in ([False,True] if t>=.562 else [False]):
                    U,V,tau = (.0095,.00995,.0394) if pure else (.0095,.0087,.037)
                    def split(u):
                        x3 = hit(u,last)
                        p3 = slope(x3)
                        y = (math.log(response(last,p3)/ell(last))-
                             math.log(response(first,p3)/ell(first))+F(ray(x3,first))-F(u))
                        if pure:
                            return y,1.
                        r0 = delta/2+abs(delta)*y/(2*tau+abs(delta))
                        lam = math.expm1(r0)/math.expm1(delta) if delta else .5
                        return 2*tau*y/(2*tau+abs(delta)),lam
                    for u in points:
                        d,lam = split(u)
                        self.assertTrue(0<=lam<=1 and abs(d)<tau)
                        W = math.exp(F(u)+V*d/tau)
                        for k,v in enumerate(views):
                            x = hit(u,v)
                            p = slope(x)
                            dc,_ = split(ray(x,last))
                            B = math.exp(F(ray(x,first))-U*dc/tau)*ell(first)/response(first,p)
                            bump = response(v,p,B=B)
                            plane = response(v,ZERO,(1-lam)*W/D(first),lam*W)
                            if k<2:
                                target = ell(v)*math.exp(F(u))
                                self.assertLess(abs(math.log(bump/target)),.01)
                                self.assertLess(abs(math.log(plane/target)),.01)
                            else:
                                gain = 1 if pure else math.exp(delta/2)
                                diff = math.log(bump/(gain*plane))
                                self.assertAlmostEqual(diff,d*(1-(U+V)/tau),places=12)
                                self.assertLess(abs(diff),.02)

    def test_exact_ray_numerical_check(self):
        data = load("orbit.json")
        for sign in (1,-1):
            ref = data[str(sign)]
            counts = ref["counts"]
            for t in (.35,.42,.578):
                views = triple(t,sign)
                centre = tuple(map(float,ref["centre"]))
                u = centre
                # The sign ordering and indices are independent of orbit.path.
                cycle = [(2,1),(2,3),(1,3),(1,2),(3,2),(3,1)]
                logs = []
                for (i,j),n in zip(cycle,counts*2,strict=True):
                    for _ in range(n):
                        x = hit(u,views[i-1])
                        p = slope(x)
                        self.assertLess(math.dist(ray(x,views[i-1]),u),1e-12)
                        u = ray(x,views[j-1])
                        logs.append(math.log(response(views[j-1],p)/response(views[i-1],p)))
                self.assertLess(math.dist(u,centre),1e-10)
                self.assertEqual(len(logs),ref["steps"])
                gap = math.fsum(logs)/len(logs)
                lo,hi = map(float,ref[f"gap_{round(t*1000)}"])
                self.assertLess(lo,gap)
                self.assertLess(gap,hi)
                if t==.578:
                    x,y,z = map(float,ref["Q578"])
                    for a in range(360):
                        coords = (32*math.cos(math.radians(a)),32*math.sin(math.radians(a)))
                        q = [math.log(response(v,slope(coords))/ell(v))-
                             quadratic(((x,y),(y,z)),ray(coords,v)) for v in views]
                        self.assertLess((max(q)-min(q))/.04,float(ref["norm_578"][1]))

    def test_fermat_and_loop(self):
        data = load("linear.json")
        for sign in (1,-1):
            views = triple(.578,sign)
            a,b,c = [camera(v) for s,v in views]
            u,v = step(b,-1,a),step(c,-1,a)
            g = [step(camera(step(s,1,h)),-1,camera(s)) for s,h in views]
            U,V = step(g[1],-1,g[0]),step(g[2],-1,g[0])
            vertices = (v,ZERO,u)
            x = tuple(math.fsum(k)/3 for k in zip(*vertices,strict=True))
            for _ in range(400):
                inv = [1/math.dist(x,w) for w in vertices]
                x = tuple(dot(inv,k)/math.fsum(inv) for k in zip(*vertices,strict=True))
            ref = data[str(sign)]
            self.assertAlmostEqual(sum(math.dist(x,w) for w in vertices),
                                   float(ref["fermat_sum"][0]),places=13)
            n = data["panels_per_edge"]
            coeff = list(map(float,ref["half_sides"]))
            pairs = [(u,U),(step(u,-1,v),step(U,-1,V)),(step(ZERO,-1,v),step(ZERO,-1,V))]
            x = ZERO
            for k,(d,L) in zip(coeff,pairs,strict=True):
                x = step(x,-16*k,d)
            origin = x
            increments = []
            for orientation in (1,-1):
                for k,(d,L) in zip(coeff,pairs,strict=True):
                    dt = 32*k/n
                    for _ in range(n):
                        mid = step(x,orientation*dt/2,d)
                        increments.append((dt/height(mid),orientation*dot(L,slope(mid))))
                        x = step(x,orientation*dt,d)
            self.assertLess(math.dist(x,origin),1e-12)
            residual = math.fsum(w*r for w,r in increments)/math.fsum(w for w,r in increments)
            self.assertAlmostEqual(abs(residual)/.04,float(ref["cycle_optimum"][0]),places=13)
            self.assertLess(abs(math.fsum(w*(residual-r) for w,r in increments)),1e-12)


if __name__=="__main__":
    unittest.main(verbosity=2)
