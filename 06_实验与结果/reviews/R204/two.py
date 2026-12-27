"""R204. Certified bounds for two old views and one adaptive repeat."""
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
LIB = HERE.parent/"R196"/"certificate.py"
HASH = sha256(LIB.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
if HASH != "9cd46077bb865deefa6fea76a1038df07072baa8c9de5d60f42bf8121e71f724":
    raise ArithmeticError("verify R196 dependency")
M = runpy.run_path(str(LIB))
(I,S,R,need,unit,lin,plus,dot,times,norm,num,lamp,upper,decay) = (
    M[k] for k in "I S R need unit lin plus dot times norm num lamp upper_disk decay".split())
rows = json.loads(M["M"]["VECTORS"].read_text(encoding="utf8"),parse_float=Decimal)
data, = (r["views"] for r in rows if r["k"]==0)
pair = [tuple(unit(tuple(map(I,r[key]))) for key in ("s","v")) for r in data]
need(len(pair)==2,"pair")
X = I(".03770")
U = I(".0092")
V = I(".0087")
EPS = I(".01")


def minus(a,b):
    return plus(a,times(-1,b))


def w(s,v):
    return lin(plus(s,v)+(s[2]+v[2],))


def scale(s,v):
    return s[2]+v[2]


def old_pair():
    (s1,v1),(s2,v2) = pair
    a1,a2 = lin(v1),lin(v2)
    b1,b2 = lin(s1),lin(s2)
    c1,c2 = w(s1,v1),w(s2,v2)
    g = minus(minus(c2,b2),minus(c1,b1))
    # H = -g g' / (1024 g'.(a1-a2)).
    h = 1/(1024*(-dot(g,minus(a1,a2))))
    need(h.a>0,"drift")
    errparts = []
    for l,r in ((b1,b2),(c1,c2)):
        m = max(norm(l),norm(r),key=lambda t:t.b)*R
        errparts.append((m/(1-m))*norm(minus(l,r))*R)
    projection = 2*h*(dot(g,a2).sq()-dot(g,a1).sq()).absmax()
    mismatch = sum(errparts)+projection
    D1,D2 = scale(s1,v1),scale(s2,v2)
    flat = (D1/D2).log().absmax()
    need(mismatch.b<I(".0008").a and (U+mismatch).b<EPS.a,"old hill")
    need(flat.b<I(".0013").a and (V+flat).b<EPS.a,"old plane")
    need((X-U-V).b<2*EPS.a and X.a>U.b+V.b,"new pair")
    # Bounds on the actual coefficients A+B. Optical coordinates |u_i|<=64.
    # The two projections of any initial or new intersection are within 66.
    need(2*norm(minus(a1,a2)).b<I(2).a,"pad")
    within = I(66)*(g[0].absmax()+g[1].absmax())
    Fmax = h*within.sq()/2
    # |log R_j| <= R*|b_j-c_j|/(1-R max(|b_j|,|c_j|)).
    hill = max((R*norm(minus(b,c))/(1-R*max(norm(b),norm(c),key=lambda x:x.b))
                for b,c in ((b1,c1),(b2,c2))),key=lambda z:z.b)
    need(min(D1.a,D2.a)>S,"flat normalization")
    Dmax = max(D1,D2,key=lambda z:z.b)
    # log(6.1)=2log(2)+log(1.525)
    log61 = 2*I(2).log()+I("1.525").log()
    budget = [Fmax+2*(hill+U), Fmax+Dmax.log()+2*V]
    need(max(x.b for x in budget)<log61.a,"dynamic range")
    return dict(g=[z.fmt() for z in g],h=h.fmt(),remainder=[x.fmt() for x in errparts],
                quadratic=projection.fmt(),curve_error_upper=mismatch.fmt(),
                plane_error_upper=flat.fmt(),F_upper=Fmax.fmt(),coefficient_log_spans=[t.fmt() for t in budget])


def bound(s,v,arc):
    base = 1/decay(X)
    a,c = lin(s),w(s,v)
    cells = []
    def visit(left,right,level):
        t = lamp(arc,I.raw(left,right))
        need(t[2].a>R.b and s[2].a>R.b and v[2].a>R.b,"positive")
        ratio = num(lin(t),c),num(a,w(t,v))
        K = scale(s,v)/scale(t,v)
        inv = 1/K
        cap = base*I.raw(max(S,K.a,inv.a),max(S,K.b,inv.b)).sqrt()
        high = upper(ratio,cap,1)
        low = upper(ratio[::-1],cap,-1)
        if max(high,low)<0:
            cells.append((left,right,level,high,low))
            return
        need(level<28,("undecided",left,right,high,low))
        mid = (left+right)//2
        visit(left,mid,level+1)
        visit(mid,right,level+1)
    visit(I("-.82").a,I(".82").b,0)
    need(all(x[1]==y[0] for x,y in zip(cells,cells[1:])),"cover")
    return dict(cells=len(cells),max_depth=max(x[2] for x in cells),
                residuals=[max(x[i] for x in cells) for i in (3,4)],
                sha256=sha256(json.dumps(cells,separators=(",",":")).encode("ascii")).hexdigest())


def run():
    for arc,_ in pair:
        n = unit((I(0),I(63),I(-77)))
        need((arc[1]*n[1]+arc[2]*n[2]).a>0,"axis")
        need(lamp(arc,I(".82"))[2].b<I(".35").a,"edge")
    return dict(base=HASH,unit=S,source=M["VHASH"],first=old_pair(),
                third={f"view{i+1}_arc{j+1}":bound(s,v,arc)
                       for i,(s,v) in enumerate(pair) for j,(arc,_) in enumerate(pair)})


if __name__=="__main__":
    text = json.dumps(run(),indent=2,sort_keys=True)+"\n"
    out = HERE/"two.json"
    if sys.argv[1:]==["--create"]:
        with out.open("x",encoding="ascii",newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create or no args")
    need(text==out.read_text(encoding="ascii"),"archive")
    print(text.strip())
