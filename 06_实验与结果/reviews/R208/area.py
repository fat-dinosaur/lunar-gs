"""R208. Certify a separating design for three views, with finite 2-D kernels."""
from pathlib import Path
import json
import sys
from hashlib import sha256
from fractions import Fraction as F
import runpy

HERE = Path(__file__).resolve().parent
inputs = HERE.parent/"R193"/"bounds.py"
digest = sha256(inputs.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
if digest != "7dd9eaf86e4ba712389259073823eec07d8c48ff411ca9bf0a517b0e539b9379":
    raise ArithmeticError("check interval dependency")
M = runpy.run_path(str(inputs))
I,S,unit,need,VF,D = (M[n] for n in ("I","S","unit","need","VECTORS","Decimal"))
src = sha256(VF.read_bytes()).hexdigest()
need(src=="00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44","vectors")
rows = json.loads(VF.read_text(encoding="utf8"), parse_float=D)
data, = (r["views"] for r in rows if r["k"]==0)
s1,s2 = [unit(tuple(map(I,r["s"]))) for r in data]
v1,v2 = [unit(tuple(map(I,r["v"]))) for r in data]


def add(x,y):
    return x[0]+y[0],x[1]+y[1]


def mul(f,x):
    return f*x[0],f*x[1]


def sub(x,y):
    return x[0]-y[0],x[1]-y[1]


def dot(x,y):
    return x[0]*y[0]+x[1]*y[1]


def sq(x):
    return x[0].sq()+x[1].sq()


def axis(v):
    return v[0]/v[2],v[1]/v[2]


a1,a2 = axis(v1),axis(v2)
a3 = add(mul(I(".7"),a1),mul(I(".3"),a2))
v3 = unit((*a3,I(1)))
tu = s1[2]+v1[2]-v3[2]
tn = s1[1]+(tu-s1[2])*77/63
t = -(1-tn.sq()-tu.sq()).sqrt(),tn,tu
axis_n = 63*s1[1]-77*s1[2]
need((77*t[1]+63*t[2]).a>0 and tu.a>I(".35").b and axis_n.a>0,"positive branch")
base = sub(a1,a2)
need(base[0].a>0 and sq(a3).b<I(".45").sq().a,"baseline")
skew = base[1]/base[0]
sun,view,cam = [s1,s2,t],[v1,v2,v3],[a1,a2,a3]
for f in cam:
    need(sq(f).b<I(".42").sq().a,"contraction")
for f in sun:
    need(f[2].a>I(".35").b,"sunlight")


def decay(q):
    # exp(-q). Horner evaluation of degree 18, next term < 1/10^15.
    need(0 <= q.a <= q.b <= S,"series range")
    lo = hi = S
    for k in range(18,0,-1):
        lo,hi = S+((-q.b*hi)//(k*S)),S-(q.a*lo)//(k*S)
    return I.raw(lo-1,hi)


def height(x,sign):
    return (2*sign)*decay(sq(x)/2048) if sign else I(0)


def intersect(u,j,sign):
    if not sign:
        return u,I(0)
    # Invariance of the true solution in every interval, never a float iteration.
    z = I(0,2) if sign==1 else I(-2,0)
    for _ in range(9):
        z = height(add(u,mul(z,cam[j])),sign)
    return add(u,mul(z,cam[j])),z


def mapstep(u,j,alt):
    x,z = intersect(u,2,1)
    b = add(u,mul(z,sub(a3,cam[j])))
    y,z0 = intersect(b,j,alt)
    h = z-z0
    need(h.a>0,"direction")
    shift = mul(h,sub(a3,cam[j]))
    for vec in (u,x,b,y,add(u,shift)):
        need(max(r.absmax().b for r in vec)<64*S,"field")
    return shift, mul(-z/1024,x), mul(-z0/1024,y)


def evaluate(m,off,j,alt):
    shift,_,_ = mapstep(m,j,alt)
    after,_,_ = mapstep(add(m,shift),off,alt)
    return add(shift,after)[0],shift[0]


def order(center,alt,N):
    # j=0 for original 1 and j=1 for original 2, all along a fixed baseline.
    gaps,left,right = [],[],[]
    for i in range(N):
        m = I(center), I(F(2*i-N,2*N),F(2*i-N+2,2*N))
        fr,r = evaluate(m,0,1,alt)
        fl,l = evaluate(m,1,0,alt)
        gaps.append(fr-fl)
        left.append(l)
        right.append(r)
    need(max(x.b for x in left)<0<min(x.a for x in right),"directions")
    gap = M["hull"](*gaps)
    need((gap.a>0 if center<0 else gap.b<0),("commutator",center,gap.fmt()))
    return gap,M["hull"](*left),M["hull"](*right)


def endpoints(p,j):
    def inc(f):
        r = f[2]-dot(f,p)
        need(r.a>0,"positive")
        return r
    i,k = inc(sun[j]),inc(t)
    return M["hull"](k/i,(k/i)*((i+inc(view[j]))/(k+inc(v3))))


def jac(p,q,j):
    def d(x,k):
        return 1-dot(x,cam[k])
    return d(p,j)*d(q,2)/(d(p,2)*d(q,j))


def compare(center,alpha,alt,j,end,nx,ny):
    # p and q are physical slopes before/after the change of candidate.
    low,hi = (I(0),end.hi()) if j==0 else (end.lo(),I(0))
    margins = []
    for i in range(nx):
        r = low+(hi-low)*I(F(i,nx),F(i+1,nx))
        for k in range(ny):
            y = I(F(2*k-ny,2*ny),F(2*k-ny+2,2*ny))+r*skew
            dx,p,q = mapstep((center+r,y),j,alt)
            change = jac(p,q,j)
            need(change.a>0,"orientation")
            H,F0 = endpoints(p,j),endpoints(q,j)
            if center<0:  # lower(hill) vs upper(other); need to cover
                ratio = H.lo()*decay(I(".044")+alpha*dx[0])/(F0.hi()*change)
            else:  # upper(hill) vs lower(other); need no double counting
                ratio = F0.lo()*change*decay(I(".044")-alpha*dx[0])/H.hi()
            margins.append(ratio.a-S)
    need(min(margins)>0,("ratio",center,j,min(margins)))
    return min(margins)


def proof():
    cases = []
    for center,alpha,alt in [(-29,"-.0115",0),(34,".014",0),(-20,"0",-1),(20,"0",-1)]:
        n = 128 if alt==0 else 384
        gap,l,r = order(center,alt,n)
        residual = [compare(center,I(alpha),alt,j,end,10,8) for j,end in enumerate((r,l))]
        cases.append(dict(center=center,alpha=alpha,alternative=alt,order_cells=n,gap=gap.fmt(),
                          left=l.fmt(),right=r.fmt(),rect=[10,8],strict_slack=residual))
    return dict(integer_scale=S,source=src,dependency=digest,view=[z.fmt() for z in v3],
                sun=[z.fmt() for z in t],skew=skew.fmt(),cases=cases)


if __name__=="__main__":
    text = json.dumps(proof(),sort_keys=True,indent=2)+"\n"
    out = HERE/"area.json"
    if sys.argv[1:]==["--create"]:
        with out.open("x",encoding="ascii",newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create or no args")
    need(out.read_text(encoding="ascii")==text,"archive")
    print(text.strip())
