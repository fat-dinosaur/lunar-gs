"""R222. Uniform separation with the same camera and displacement class as R219."""
from hashlib import sha256
from pathlib import Path
from fractions import Fraction as F
import json
import runpy
import sys

HERE = Path(__file__).resolve().parent
lib = HERE.parent / "R215" / "matched.py"
digest = sha256(lib.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if digest != "43682254c911b2251db77885d26170fbcf36cbd803e8c3ff53cdd29f06433657":
    raise ArithmeticError("check R215 source")
M = runpy.run_path(str(lib))
I,S,need,sq,dot,add,sub,mul,a,v,d,e,n,half,v1,v2,s1,s2,decay,D1,D2,w,vertices = (
    M[k] for k in "I S need sq dot add sub mul a v d e n half v1 v2 s1 s2 decay D1 D2 w vertices".split())
tU = D1-v[2]
tN = s1[1]+77*(tU-s1[2])/63
t = (-(1-tU.sq()-tN.sq()).sqrt(),tN,tU)
need(tU.a > I(".35").b and (77*tN+63*tU).a>0,"lamp")
LIMIT = (I(".0438"), I(".0440"))
H = 13
K = I("1.20")
C = I("1.38")
N = 20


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


def lower(x,y,sg,ref):
    jump,g1,g2 = project(x+32*sg,y)
    # For east: old - exp(.0440) * new. For west: exp(-.0438) * new - old.
    def endpoint(a):
        return a.a if sg>0 else -a.b
    terms = [(endpoint(g),endpoint(h),endpoint(-ref)) for g,h in zip(g1,g2)]
    best = min(f*w(b-z)+g*w(b+z)+r*w(b)
               for b,z in vertices(x,jump) for f,g,r in terms)
    # Worst radiance factor lies in [1,1.38] after normalization by local min.
    return best*50 if best>=0 else best*69


def test(sg):
    ref = decay(LIMIT[0]) if sg<0 else 1/decay(LIMIT[1])
    Y = [I(F(k,N),F(k+1,N)) for k in range(-H*N,H*N)]
    X = [I(F(k,N),F(k+1,N)) for k in range(-15*N,15*N)]
    total = sum(lower(x,y,sg,ref) for x in X for y in Y)
    margin = I(F(total,8*50*S*S*N*N*20*2*H))
    print("margin",sg,margin.fmt(),flush=True)
    need(margin.a>0,"positive area margin")
    return dict(cells=len(X)*len(Y),sign=sg,margin=margin.fmt())


def run():
    beta = mul(1/tU,t)
    omega = mul(1/D1,add(t,v))
    need(sq(beta).b<I("1.8").sq().a and sq(omega).b<I(".8").sq().a,"direction")
    need(sq(sub(beta,omega)).b<I("1.2").sq().a,"contrast")
    r = I(".038")
    lam_lo = (1-r*I("1.8"))/(1+r.sq()).sqrt()
    lam_hi = 1+r*I("1.8")
    ls = r*I("1.2")/(1-r*I(".8"))
    need(lam_lo.b < (1-ls).a and lam_hi.a > (1+ls).b,"envelope")
    cap = K*lam_hi/lam_lo
    need(cap.b<C.a,"cap")
    def penalty(c):
        u = (c-1)*I(".15")/(2*H)
        return ((1+u)/(1-u)).log()
    flat = -(D1*(1/D1+1/D2)/2).log()
    noise,theta = I(".04"),I(".0432")
    top = flat+noise+penalty(K)
    bottom = sum(LIMIT)-noise-penalty(C)
    print("bounds",top.fmt(),bottom.fmt(),flush=True)
    need(flat.a>0 and top.b<theta.a and theta.b<bottom.a,"decision")
    return dict(source=M["M"]["src"],dependency=digest,scale=S,intervals_per_m=N,
                lamp=[q.fmt() for q in t],contrast=cap.fmt(),flat=flat.fmt(),
                flat_cost=penalty(K).fmt(),curved_cost=penalty(C).fmt(),
                upper_flat=top.fmt(),lower_curved=bottom.fmt(),theta=theta.fmt(),
                cases=[test(-1),test(1)])


if __name__=="__main__":
    path = HERE/"bridge.json"
    t = json.dumps(run(),sort_keys=True,indent=2)+"\n"
    if sys.argv[1:]==["--create"]:
        with path.open("x",encoding="ascii",newline="\n") as f:
            f.write(t)
    elif sys.argv[1:]:
        raise SystemExit("arguments")
    need(path.read_text(encoding="ascii")==t,"saved results")
