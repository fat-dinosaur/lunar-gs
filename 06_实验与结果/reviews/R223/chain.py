"""R223. Fixed-order transport on a strip, with unknown differential pointing."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import json
import sys
import runpy

HERE = Path(__file__).resolve().parent


def checked(file, expected):
    f = HERE.parent / file
    if sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() != expected:
        raise ArithmeticError(file)
    return runpy.run_path(str(f))


A = checked("R213/cycles.py","7dc8a3d0a46fb06b560f7667f544902b046d55f322ddc0196dafeb3dddc741d2")
B = checked("R222/bridge.py","cb6b34c563a795bb56019fb908f3c1dbec50aa2c34b42f26dc3d78e7cbbac1e1")
I,S,need,sq,dot,add,sub,mul,a,v,d,e,n,half,v1,v2,s1,s2,t,decay,vertices,w = (
    B[k] for k in "I S need sq dot add sub mul a v d e n half v1 v2 s1 s2 t decay vertices w".split())
def ln(x):
    y = A["ln"](x)
    return I.raw(y.a,y.b)
K = I(2)
N = 134
R = I("-.0001",".0001")
target = I(".08")*N+2*ln(K)
limit = target+I(".015")  # Strict surplus left for spatial approximation.
views = ((s1,v1,add(a,half)), (s2,v2,sub(a,half)))


def frame(f):
    return dot(f,e),dot(f,n),f[2]


T,V = frame(t),frame(v)


def coeff(s,v,a):
    x,y = dot(a,e),dot(a,n)
    i = ln(t[2]/s[2])
    j = ln(t[2]*(s[2]+v[2])/(s[2]*(t[2]+V[2])))
    return frame(s),frame(v),x,y,min(i.a,j.a),max(i.b,j.b)


data = [coeff(*p) for p in views]


def along(s0,D,side):
    s = s0+R
    total = excursion = 0
    for m in range(N):
        j = m%2
        L,W,ae,an,low,high = data[j]
        y = D*I(F(2*m-N+1,2))+R
        h = I(0,2)
        for _ in range(4):
            x0,y0 = s+ae*h,y+an*h
            h = 2*decay((x0.sq()+y0.sq())/2048)
        x0,y0 = s+ae*h,y+an*h
        p = mul(-h/1024,(x0,y0))
        i,g,r,q = (f[2]-dot(p,f) for f in (T,V,L,W))
        need(min(i.a,g.a,r.a,q.a)>0,"reflection")
        la = i/r
        ls = la*(r+q)/(i+g)
        if side<0:
            total += A["log_value"](min(la.a,ls.a))-100-high
        else:
            total += low-A["log_value"](max(la.b,ls.b))-100
        s = s+(-d if j else d)*h
        excursion = max(excursion,(s-s0).absmax().b)
        need(s.absmax().b<38*S and (y+D).absmax().b<21*S,"field")
    return total,excursion


def cover(k,N0,rows):
    D = I(F(k, N0),F(k+1,N0))
    west,u = along(I(-32),D,-1)
    east,v = along(I(32),D,1)
    if west+east > limit.b:
        rows.append((k,N0,west,east,max(u,v)))
        return
    need(N0<10240,("insufficient",k,N0,west,east))
    for a in (0,1):
        cover(2*k+a,2*N0,rows)


def sign_test(sign):
    # R222 for hill versus pit only. K=2 gives cap 2.30, exponent 0.030.
    N0 = 4
    q = decay(I(".030"))
    ref = q if sign<0 else 1/q
    X = [I(F(k,N0),F(k+1,N0)) for k in range(-15*N0,15*N0)]
    Y = [I(F(k,N0),F(k+1,N0)) for k in range(-13*N0,13*N0)]
    def cell(x,y):
        jump,g1,g2 = B["project"](x+32*sign,y)
        def endpoint(r):
            return r.a if sign>0 else -r.b
        terms = [(endpoint(g),endpoint(h),endpoint(-ref)) for g,h in zip(g1,g2)]
        m = min(a*w(b-z)+d*w(b+z)+r*w(b)
                for b,z in vertices(x,jump) for a,d,r in terms)
        return m*10 if m>=0 else m*23
    total = sum(cell(x,y) for x in X for y in Y)
    margin = I(F(total,8*10*S*S*N0*N0*20*26))
    print("opposite",sign,margin.fmt(),flush=True)
    need(margin.a>0,"opposite")
    return margin.fmt()


def finite_grid():
    # Purely a mathematical witness for finiteness. Units of the grid are m.
    L = F(1,1)-F(16,1000)
    need(L**(-N)<9 and F(N*9,1000)<F(13,10),"inverse chain")
    b = 1-F(42,100)*F(38,1000)
    need(F(2,5)*F(38,1000)/b<1-L,"derivative")
    need(F(2,5)*F(2,1000)/b**3/L < F(1,1000),"log Jacobian")
    h = F(142,100)*F(1,10**12)  # covers the diagonal
    # exp(1.3*h)-1 <= 2*h; grid L1 <= 4 times the translation modulus
    err = 3*4*(2*h+36*h*10000)
    need(err/(1-err)<F(7,10**6),"log transfer")
    need(8*N*F(7,10**6)<F(15,1000),"chain margin")
    # All scenes and materials within one world, one scene gain factored out.
    for sun,view in ((s1,v1),(s2,v2),(t,v)):
        D = sun[2]+view[2]
        need(sq(mul(1/sun[2],sun)).b<I("1.8").sq().a,"slope sensitivity")
        need(sq(mul(1/D,add(sun,view))).b<I(".8").sq().a,"denominator")
        ratio=B["D1"]/D
        need(ratio.a>I(".998").a and ratio.b<I("1.002").b,"material")
    need(F(2)*F(1002,998)*F(10684,9316)*F(10304,9696)<3,"per-image ratio")


def run():
    finite_grid()
    rows = []
    for k in range(-24,24):
        cover(k,80,rows)
    need(sum(F(1,q) for i,q,*_ in rows)==F(3,5),"length")
    left = F(-3,10)
    for i,q,*_ in rows:
        need(F(i,q)==left,"partition")
        left = F(i+1,q)
    need(left==F(3,10),"end")
    worst = min(a+b for _,_,a,b,_ in rows)
    print(len(rows),worst,limit.b,flush=True)
    table = "index,denominator,west,east,excursion\n"+"".join(
        ",".join(map(str,r))+"\n" for r in rows)
    # Same normalized radiance comparison as R222, with a larger K.
    cap = I("2.30")
    m = I(".038")
    need((K*(1+m*I("1.8"))*(1+m.sq()).sqrt()/(1-m*I("1.8"))).b<cap.a,"cap")
    u = (cap-1)*I(".15")/26
    spare = I(".06")-I(".04")-ln((1+u)/(1-u))
    need(spare.a>0,"opposite shift")
    result = dict(scale=S,steps=N,intervals=len(rows),input=META,
                  worst=I.raw(worst,worst).fmt(),target=target.fmt(),
                  margin=(I.raw(worst,worst)-target).fmt(),
                  excursion=I.raw(0,max(r[4] for r in rows)).fmt(),
                  table_sha256=sha256(table.encode("ascii")).hexdigest(),
                  sign_check=[sign_test(-1),sign_test(1)],sign_remaining=spare.fmt())
    return {"cells.csv":table,"path.json":json.dumps(result,sort_keys=True,indent=2)+"\n"}


META = B["M"]["M"]["src"]
if __name__=="__main__":
    for name,data0 in run().items():
        file = HERE/name
        if sys.argv[1:]==["--create"]:
            with file.open("x",encoding="ascii",newline="\n") as f:
                f.write(data0)
        elif sys.argv[1:]:
            raise SystemExit("arguments")
        need(file.read_text(encoding="ascii")==data0,"archive")
        if name.endswith("json"):
            print(data0)
