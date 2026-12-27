"""R196. Proof over a continuum of new illuminations, with no floating point."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from sys import argv
import json
import runpy

HERE = Path(__file__).resolve().parent
DEP = HERE.parent / "R193" / "bounds.py"
LIB = sha256(DEP.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if LIB != "7dd9eaf86e4ba712389259073823eec07d8c48ff411ca9bf0a517b0e539b9379":
    raise ArithmeticError("recheck R193 dependency")
M = runpy.run_path(str(DEP))
I, S, need, unit, decay, lamp = (M[x] for x in ("I","S","need","unit","decay","lamp"))
VHASH = sha256(M["VECTORS"].read_bytes()).hexdigest()
need(VHASH == "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44", "vectors")
s,v,box,a = M["central"]()
R = decay(I(".5"))/16
D = unit((I(1), I(".04637")))
T = (-D[1], D[0])
O = (I(0),I(0))


def plus(x,y):
    return x[0]+y[0],x[1]+y[1]


def times(c,x):
    return c*x[0],c*x[1]


def dot(x,y):
    return x[0]*y[0]+x[1]*y[1]


def norm(x):
    return (x[0].sq()+x[1].sq()).sqrt()


def mv(m,x):
    xx,xy,yy = m
    return xx*x[0]+xy*x[1],xy*x[0]+yy*x[1]


def lin(light):
    return (light[0]/light[2],light[1]/light[2])


def mix(light):
    return tuple((x+y)/(light[2]+v[2]) for x,y in zip(light[:2],v[:2],strict=True))


def num(b,c):
    # (1-b.p)(1-c.p) = 1 + w.p + p' Q p
    return times(-1,plus(b,c)),(b[0]*c[0],dot(b,(c[1],c[0]))/2,b[1]*c[1])


def terms(t):
    # x=log normalized Lambert ratio, y=log normalized LS ratio, delta=log K.
    return (num(lin(t),O),num(lin(s),O)), (num(lin(t),mix(s)),num(lin(s),mix(t))), (s[2]+v[2])/(t[2]+v[2])


def diff(r,k):
    (w,q),(d,m) = r
    return 1-k, plus(w,times(-k,d)), tuple(i-k*j for i,j in zip(q,m,strict=True))


def upper_disk(r,k,sign):
    # Upper bound for numerator - k*denominator. Polynomial majorant on |p|<=R.
    c,w,m = diff(r,k)
    a,b,d = m
    lam = I.raw(max(0,a.b,d.b)+b.absmax().b, max(0,a.b,d.b)+b.absmax().b)
    anchor = times(sign*R,D)
    corr = plus(times(lam,anchor),times(-1,mv(m,anchor)))
    out = c+lam*R.sq()+dot(corr,anchor)+R*norm(plus(w,times(-2,corr)))
    simple = c+lam*R.sq()+R*norm(w)
    return min(out.b,simple.b)


H = I(".0018121")
B = 2*H
E = I(".04")
G0 = 1/decay(E)
G1 = 1/decay(E+B)
G2 = 1/decay(E-B)


def check_cell(b,shift):
    t = lamp(s,b)
    need(t[2].a>R.b, "illumination")
    x,y,K = terms(t)
    A = I.raw(max(S,K.a),max(S,K.b))
    # (1) pure LS hill vs spatial mixture on plane, free gain
    z = 1/K
    Kabs = I.raw(max(S,K.a,z.a),max(S,K.b,z.b))
    limit = G0*Kabs.sqrt()
    u = upper_disk(y,limit,1)
    l = upper_disk(y[::-1],limit,-1)
    # (2) spatial mixtures, bounded gain uncertainty.
    upper = G1 if shift else G0
    lower = G2 if shift else G0
    yl = upper_disk(y[::-1],lower*A,-1)
    yu = upper_disk(y,upper,1)
    xu = upper_disk(x,upper*K,1)
    return (u,l,yl,min(yu,xu)), ("LS" if yu<=xu else "L")


def cover():
    # b=-t_E. Even the two small outer margins beyond t_U=.35 are checked.
    for sign in (-1,1):
        need(lamp(s,I(sign)*I(".82"))[2].b < I(".35").a, "coverage")
    need(lamp(s,I(0))[2].a>I(".35").b, "nonempty")
    records = []
    def walk(l,r,shift,depth):
        v,law = check_cell(I.raw(l,r),shift)
        if max(v)<0:
            records.append((l,r,shift,law,depth,*v))
            return
        need(depth<38, ("unresolved",l,r,v))
        mid = (l+r)//2
        walk(l,mid,shift,depth+1)
        walk(mid,r,shift,depth+1)
    walk(I("-.82").a,I(".46").b,False,0)
    walk(I(".46").a,I(".82").b,True,0)
    need(all(z[0]<z[1] for z in records) and
         all(p[1]==q[0] for p,q in zip(records,records[1:])), "no gaps")
    return dict(cells=len(records),depth=max(x[4] for x in records),
                counts={k:sum(x[3]==k for x in records) for k in ("LS","L")},
                units=S, largest_residuals=[max(x[i] for x in records) for i in range(5,9)],
                narrowest=min(records,key=lambda x:x[1]-x[0]),
                fingerprint=sha256(json.dumps(records,separators=(",",":")).encode("ascii")).hexdigest())


def logm(r,p):
    def at(poly):
        w,m = poly
        return 1+dot(w,p)+dot(p,mv(m,p))
    return (at(r[0])/at(r[1])).log()


def variations(poly,dr,dt):
    # p=p0+dr*D+dt*T; Taylor expansion is exact.
    c,w,m = poly
    p0 = times(R,D)
    out = c+dot(w,p0)+dot(p0,mv(m,p0))
    grad = plus(w,times(2,mv(m,p0)))
    return (out+dot(grad,D)*dr+dot(grad,T)*dt+
            dot(D,mv(m,D))*dr.sq()+dot(T,mv(m,T))*dt.sq()+
            2*dot(D,mv(m,T))*dr*dt)


def nearby(r,n):
    # Position X in signed frame = (32+xi)D+eta*T, xi^2+eta^2 <= r^2.
    for j in range(n):
        beta = r*I(F(2*j-n,n), F(2*j+2-n,n))
        span = (r.sq().hi()-beta.sq().lo()).sqrt().hi()
        left,right = 32-span,32+span
        def peak(t):
            return t*decay(t.sq()/2048)/512
        along = I.raw(min(peak(left).a,peak(right).a),R.b)*decay(beta.sq()/2048)
        cross = beta*decay(I.raw(left.a,right.b).sq()/2048)/512*decay(beta.sq()/2048)
        yield along-R,cross


def positive_known():
    t = lamp(s,I(".53726844"))
    x,y,K = terms(t)
    need(K.a>S, "flat upper endpoint is LS")
    p0 = times(R,D)
    exact = [logm(x,p0)-K.log(), logm(y,p0)]
    need(min(r.a for r in exact)>I(".043624").b,"point separation")
    radius = I(".51")
    need((I(".5")/(1-R*a)).b<radius.a,"nearby")
    threshold = I(".04360")
    checks = [diff(x,K/decay(threshold)),diff(y,1/decay(threshold))]
    mins = [min(variations(f,dr,dt).a for dr,dt in nearby(radius,16)) for f in checks]
    need(min(mins)>0,"integrated separation")
    # Opposite probe. Its sign must be below the upper endpoint on a plane.
    c = times(32,D)
    rx = plus(c,times(2*decay(I(".5"))/v[2],v[:2]))
    max_dist = I(".5")+4*a
    need(max_dist.b<I("2.1").a,"far")
    # X projects within 2.1 of 32D up to sign, hence slope points away.
    step = I("-2.1","2.1")
    xx,yy = plus(c,(step,step))
    norm_factor = decay((xx.sq()+yy.sq())/2048)/512
    other = times(-norm_factor,(xx,yy))
    far = [logm(x,other)-K.log(),logm(y,other)]
    need(max(z.b for z in far)<0,"opposite probe")
    return dict(b="0.53726844",t=[z.fmt() for z in t],axis=[x.fmt() for x in D],
                east=[x.fmt() for x in rx],flat_span=K.log().fmt(),
                point_above=[z.fmt() for z in exact],samples=16,
                radius_half_m_lower_residuals=mins,opposite=[z.fmt() for z in far])


def positive_free():
    east,west = (lamp(s,I(x)) for x in ("-.75",".75"))
    need(east[2].a>I(".35").b and (I(".50")+2*a).b<I("1.32").a, "bracket")
    p,q = M["patch"](I(32),I("1.32"),R)
    result = M["positive"](east,west,v,p,q)
    need(result["mixture"].a>I(".08").b, "pair")
    return dict(contrast={k:z.fmt() for k,z in result.items()},
                west=[z.fmt() for z in west],east=[z.fmt() for z in east])


def check():
    return dict(integer_scale=S,source=VHASH,lib=LIB,negative=cover(),
                positive=positive_known(),pair=positive_free())


if __name__=="__main__":
    result = json.dumps(check(),sort_keys=True,indent=2)+"\n"
    target = HERE/"certificate.json"
    if argv[1:]==["--create"]:
        with target.open("x",encoding="ascii",newline="\n") as f:
            f.write(result)
    elif argv[1:]:
        raise SystemExit("expected --create or no arguments")
    need(result==target.read_text(encoding="ascii"), "stored proof differs")
    print(result.strip())
