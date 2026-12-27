"""R215: interval transport for identical apertures, using only stdlib."""
from hashlib import sha256
from pathlib import Path
from fractions import Fraction as F
import runpy
import sys
import json

HERE = Path(__file__).resolve().parent
lib = HERE.parent / "R208" / "area.py"
digest = sha256(lib.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if digest != "0b25e591229c934107e37a40df2c2dd680be0d3112f91e7bc8046a8d9e894be4":
    raise ArithmeticError("check R208 source")
M = runpy.run_path(str(lib))
I,S,need,unit,sq,dot,add,sub,mul,a1,a2,v1,v2,s1,s2,decay = (
    M[k] for k in "I S need unit sq dot add sub mul a1 a2 v1 v2 s1 s2 decay".split())
a = mul(I(".5"),add(a1,a2))
v = unit((*a,I(1)))
D1,D2 = s1[2]+v1[2],s2[2]+v2[2]
tU = (D1+D2)/2-v[2]
tN = s1[1]+77*(tU-s1[2])/63
t = (-(1-tU.sq()-tN.sq()).sqrt(),tN,tU)
half = mul(I(".5"),sub(a1,a2))
d = sq(half).sqrt()
e = unit(half)
n = (-e[1],e[0])
need(d.b < I(".40").a and sq(a).b < I(".02").sq().a, "view")
need(tU.a > I(".35").b and (77*tN+63*tU).a>0,"lamp")
LIMIT = (I(".044"),I(".045"))
C = I("1.1")


def project(x,y):
    u = add(mul(x,e),mul(y,n))
    h = I(0,2)
    for _ in range(3):
        X = add(u,mul(h,a))
        h = 2*decay(sq(X)/4096).sq()
    X = add(u,mul(h,a))
    p = mul(-h/1024,X)
    z = 1-dot(p,a)
    k = dot(p,half)/z
    i3 = tU-dot(t,p)
    total = i3 + v[2]*z
    need(z.a>0 and i3.a>0 and k.absmax().b<S,"geometry")
    def coeff(s,b,jac):
        i = s[2]-dot(s,p)
        ep = b[2]-dot(b,p)
        need(i.a>0 and ep.a>0,"visible")
        L = jac*tU*i/(2*s[2]*i3)
        return L,L*total/(i+ep)
    return d*h,coeff(s1,v1,1-k),coeff(s2,v2,1+k)


KNOTS = tuple(k*S for k in (-14,-6,6,14))


def w(x):
    # 8*S times the trapezoid value
    return min(8*S,max(0,14*S-abs(x)))


def vertices(x,jump):
    # Rectangle (x,a) divided by the lines x, x-a, x+a = any knot.
    # Distinct knots are >=8 m apart. 0<a<0.8 m, hence all cutting
    # lines meet only on the outside of the rectangle.
    l,r,z0,z1 = x.a,x.b,jump.a,jump.b
    need(0<z0<=z1<S,"displacement")
    knots = [k for k in KNOTS if l-z1<=k<=r+z1]
    for z in z0,z1:
        yield l,z
        yield r,z
        for k in knots:
            for b in k-z,k,k+z:
                if l<b<r:
                    yield b,z
    for b in l,r:
        for k in knots:
            z = abs(b-k)
            if z0<z<z1:
                yield b,z


def lower(x,y,sg,ref):
    jump,g1,g2 = project(x+32*sg,y)
    # For east: old - exp(.045) * new. For west: exp(-.044) * new - old.
    def endpoint(a):
        return a.a if sg>0 else -a.b
    terms = [(endpoint(g),endpoint(h),endpoint(-ref)) for g,h in zip(g1,g2)]
    best = min(f*w(b-z)+g*w(b+z)+r*w(b)
               for b,z in vertices(x,jump) for f,g,r in terms)
    # Worst radiance factor lies in [1,1.10] after normalization by local min.
    return best*10 if best>=0 else best*11



def test(sg,N):
    nx,ny = 30*N,20*N
    ref = decay(LIMIT[0]) if sg<0 else 1/decay(LIMIT[1])
    Y = [I(F(k,N),F(k+1,N)) for k in range(-10*N,10*N)]
    total = sum(lower(I(F(i,N),F(i+1,N)),y,sg,ref)
                for i in range(-15*N,15*N) for y in Y)
    margin = I(F(total,80*S*S*N*N*400))
    print("lower",sg,N,margin.fmt(),flush=True)
    return dict(cells=nx*ny,sign=sg,intervals_per_m=N,margin=margin.fmt()),total


def nonempty():
    # A constant, pure LS material satisfies even the global contrast condition.
    for light,cam in [(s1,v1),(s2,v2),(t,v)]:
        b = mul(1/light[2],light)
        w = mul(1/(light[2]+cam[2]),add(light,cam))
        need(sq(w).b<I(".71").sq().a and sq(sub(b,w)).b<I("1.20").sq().a,"LS")
    r = I(".038")*I("1.20")/(1-I(".038")*I(".71"))
    need(((1+r)/(1-r)).b<C.a,"nonempty")


def run(N):
    nonempty()
    b = (D1+D2).sq()/(4*D1*D2)
    flat = b.log()
    eps = (C-1)*I(".3")*I(2).sqrt()/20
    shift = ((1+eps)/(1-eps)).log()
    sep = sum(LIMIT)-2*shift-flat-I(".08")
    need(sep.a>0 and flat.a>0,"decision margin")
    theta,noise = I(".0445"),I(".04")
    need((noise+shift+flat).b<theta.a,"flat side of fixed threshold")
    need((sum(LIMIT)-noise-shift).a>theta.b,"hill and pit side of fixed threshold")
    print("spare",sep.fmt(),flush=True)
    rows,sums = zip(test(-1,N),test(1,N),strict=True)
    need(min(sums)>0,"refine")
    return dict(dependency=digest,source=M["src"],scale=S,cases=rows,flat=flat.fmt(),
                registration_each=eps.fmt(),registration_gap=shift.fmt(),residual=sep.fmt())


if __name__=="__main__":
    path = HERE/"matched.json"
    N = int(sys.argv[2]) if len(sys.argv)==3 else 16
    t = json.dumps(run(N),sort_keys=True,indent=2)+"\n"
    if len(sys.argv)==3 and sys.argv[1]=="--create":
        with path.open("x",encoding="ascii",newline="\n") as f:
            f.write(t)
    elif len(sys.argv)!=1:
        raise SystemExit("arguments")
    need(path.read_text(encoding="ascii")==t,"saved results")
