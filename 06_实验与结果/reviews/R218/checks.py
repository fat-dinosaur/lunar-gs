"""R218 exact algebra counterexample and pointwise cross-checks of conventions."""
from fractions import Fraction as F
from pathlib import Path
import runpy

m = runpy.run_path(str(Path(__file__).resolve().with_name("certify.py")))
(I, need, C, e, normal, half, a1, a2, a3, mul, dot, add, sq, geometry,
 scene, ratio, exponential, minimum, maximum) = (m[n] for n in
    "I need C e normal half a1 a2 a3 mul dot add sq geometry scene ratio exponential minimum maximum".split())


def overlaps(x,y):
    need(x.a <= y.b and y.a <= x.b, ("disjoint",x.fmt(),y.fmt()))


def geometry_test(side,r,y,t):
    # Direct mapping using horizontal vectors. Check the signed displacement
    # and the reciprocal determinant for inverse mapping on the west.
    w = add(mul(r+31*side,e),mul(y,normal))
    phi = I(0)
    for j,(a,s,v) in enumerate(((a1,m["s1"],m["v1"]),(a2,m["s2"],m["v2"]))):
        _,h,der,beta,J = geometry(r,y,side,j,t,True)
        cam,out = (a,a3) if side<0 else (a3,a)
        other = C["sub"](out,cam)
        X,z = w,I(0,2)
        for _ in range(11):
            X = add(w,mul(z,cam))
            z = 2*m["decay"](sq(X)/2048)
        p = mul(-z/1024,X)
        move = C["sub"](C["sub"](X,mul(z,out)),w)
        overlaps(dot(e,move),h)
        overlaps(dot(normal,move),I(0))
        overlaps(1+der[0][0],1/J if side<0 else J)
        overlaps(-dot(other,e)*dot(p,normal)/(1-dot(cam,p)),der[1][0])
        need((h*side*(2*j-1)).a>0,"sign")
        # Compare the two pure response ratios at this point with a
        # normalized normal, then evaluate the untranslated kernels.
        def endpoints(q):
            length = (1+sq(q)).sqrt()
            l,o,k,b = ((f[2]-dot(q,f))/length for f in (s,v,t,m["v3"]))
            return k/l,(k/(k+b))/(l/(l+o))
        H = endpoints(p)
        P = endpoints((I(0),I(0)))
        a0 = minimum(*H)/maximum(*P) if side<0 else minimum(*P)/maximum(*H)
        overlaps(beta,a0*(1+der[0][0]))
        if r.absmax().b < 10*m["S"]:
            def rho(x):
                return exponential(side*I(".0135")*x)*m["positive"](1-(x/10).sq()).sq()
            phi += beta*rho(r+h)/(2*rho(r))
        elif (r*h).a>0:
            need((r+h).absmax().a>10*m["S"],"edge spill")
    if r.absmax().b < 10*m["S"]:
        overlaps(phi,ratio(r,y,side,t)[0])


if __name__=="__main__":
    delta = F(49,1000)
    x = 1-delta+F(1,10**6)
    actual = ((1-(x-delta)**2)/(1-x**2))**2/2
    proposed = 2*(1-delta/2)**2
    infimum = 2*((1-delta)/(1-delta/2))**2
    need(1 < infimum < actual < proposed,"boundary counterexample")
    print("boundary",infimum,actual,proposed)
    count = 0
    for h in (I(".489"),C["locks"][0]):
        for side in (-1,1):
            for y in (I("-.5"),I(0),I(".5")):
                for r in map(I,("-10","-9.9","-3.22","-3.21","0","3.96","3.97","9.9","10")):
                    geometry_test(side,r,y,scene(h))
                    count += 1
    print("checked",count,"locations, two branches each")
