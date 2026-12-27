"""R213. Check the proposed midpoint cycles with interval roots and an elevation scan."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import runpy
import sys

HERE = Path(__file__).resolve().parent
LIB = HERE.parent/"R208"/"area.py"
digest = sha256(LIB.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
if digest!="0b25e591229c934107e37a40df2c2dd680be0d3112f91e7bc8046a8d9e894be4":
    raise ArithmeticError("R208 dependency")
M = runpy.run_path(str(LIB))
(I,S,need,axis,add,sub,mul,sq,dot,unit,intersect,a1,a2,s1,s2,v1,v2) = (
    M[n] for n in "I S need axis add sub mul sq dot unit intersect a1 a2 s1 s2 v1 v2".split())
base = sub(a1,a2)
D = sq(base).sqrt()
e = unit(base)
a3 = mul(I(".5"),add(a1,a2))
v3 = unit((*a3,I(1)))
locks = s1[2]+v1[2]-v3[2],s2[2]+v2[2]-v3[2]
anchors = (I("-29.88751882","-29.88751880"), I("29.24771947","29.24771949"))
K = 67


def along(q,west):
    """Fixed turn order, project to old X, then shift toward new camera."""
    pieces,width = [],0
    for i in range(2*K+1):
        j = i%2 if i<2*K else int(west)
        u = mul(q,e)
        X,z = intersect(u,j,1)
        s,v = (s2,v2) if j else (s1,v1)
        p = mul(-z/1024,X)
        pieces.append((j,p,s[2]-dot(p,s),v[2]-dot(p,v),v3[2]-dot(p,v3)))
        q = q+(-D if j else D)*z/2
        width = max(width,q.b-q.a)
        need(sq(X).b<38*38*S and q.absmax().b<38*S,"field")
    return q,width,pieces


def bracket(west):
    x = anchors[0 if west else 1]
    a,b = (along(r,west)[0]-r for r in (x.lo(),x.hi()))
    need((a.b<0<b.a) or (b.b<0<a.a),("sign",a.fmt(),b.fmt()))
    out,width,pieces = along(x,west)
    need(out.b>=x.a and out.a<=x.b and width<10**10,"enclosure")
    return pieces,dict(start=x.fmt(),left=a.fmt(),right=b.fmt(),width=width,steps=len(pieces))


def log_value(x):
    # 2*S*atanh(t/S), t=floor(S*(x-S)/(x+S)).
    # |t|<=S/3. Use integer floors in the positive odd series and bound
    # absolute scaled rounding loss by 100 units, including the tail.
    t = (x-S)*S//(x+S)
    need(3*abs(t)<=S,"atanh domain")
    u = t*t//S
    w = 0
    for k in range(35,0,-2):
        w = S//k+u*w//S
    return 2*t*w//S


def ln(x):
    need(x.a>0,"log")
    return I.raw(log_value(x.a)-100,log_value(x.b)+100)


def minimum(x,y):
    return I.raw(min(x.a,y.a),min(x.b,y.b))


def maximum(x,y):
    return I.raw(max(x.a,y.a),max(x.b,y.b))


def bound(data,h):
    n = s1[1]+(h-s1[2])*77/63
    t = -(1-n.sq()-h.sq()).sqrt(),n,h
    need(h.a>=I(".35").a and (77*n+63*h).a>0,"lamp")
    flat = [(ln(h/s[2]),ln(h*(s[2]+v[2])/(s[2]*(h+v3[2])))) for s,v in ((s1,v1),(s2,v2))]
    joint,pure = I(0),I(0)
    for west,points in zip((True,False),data,strict=True):
        for j,p,i,m,e3 in points:
            i3 = h-dot(t,p)
            L,LS = ln(i3/i),ln(i3*(i+m)/(i*(i3+e3)))
            x,y = flat[j]
            if west:
                joint += minimum(L,LS)-maximum(x,y)
                pure += LS-y
            else:
                joint += minimum(x,y)-maximum(L,LS)
                pure += y-LS
    return joint/(2*K+1),pure/(2*K+1)


def run():
    data,info = zip(bracket(True),bracket(False),strict=True)
    keys = {"match1":locks[0],"match2":locks[1],"middle":sum(locks)/2}
    rows = ["z,mixture_lower,mixture_upper,ls_lower,ls_upper"]
    passed,values = [],{}
    for k in range(350,561):
        u = I(F(k,1000))
        j,l = bound(data,u)
        rows.append(",".join([u.fmt()[0],*j.fmt(),*l.fmt()]))
        if j.a>I(".08").b:
            passed.append(k)
        else:
            need(j.b<I(".08").a,"undecided grid value")
        values[k] = j
    best = max(values,key=lambda i:values[i].a)
    need(all(m.b<values[best].a for n,m in values.items() if n!=best),"strict peak")
    need(passed==list(range(448,507)) and best==489,"scan")
    special = {k:{"height":u.fmt(),"gap":bound(data,u)[0].fmt()} for k,u in keys.items()}
    scan = "\n".join(rows)+"\n"
    out = dict(source=M["src"],interval_scale=S,dependency=digest,view=[x.fmt() for x in v3],
               root_data=info,locks=special,grid_peak=best,grid_pass=[min(passed),max(passed)],
               grid_count=len(passed),sha256=sha256(scan.encode("ascii")).hexdigest())
    return {"sun.csv":scan,"cycles.json":json.dumps(out,sort_keys=True,indent=2)+"\n"}


if __name__=="__main__":
    for name,text in run().items():
        path=HERE/name
        if sys.argv[1:]==["--create"]:
            with path.open("x",encoding="ascii",newline="\n") as f:
                f.write(text)
        elif sys.argv[1:]:
            raise SystemExit("use --create or no args")
        need(text==path.read_text(encoding="ascii"),"archive")
        print(text.strip() if name.endswith(".json") else "\n".join(text.splitlines()[:2]))
