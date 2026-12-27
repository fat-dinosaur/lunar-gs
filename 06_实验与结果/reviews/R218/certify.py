"""R218: fixed-point integer proof on two compact strips. Standard library only."""
from pathlib import Path
from hashlib import sha256
import runpy
import sys
import json

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "R213" / "cycles.py"
digest = sha256(LIB.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if digest != "7dc8a3d0a46fb06b560f7667f544902b046d55f322ddc0196dafeb3dddc741d2":
    raise ArithmeticError("R213 dependency")
C = runpy.run_path(str(LIB))
(I, S, need, add, mul, dot, sq, e, a1, a2, a3, v1, v2, v3, s1, s2,
 minimum, maximum) = (C[key] for key in
    "I S need add mul dot sq e a1 a2 a3 v1 v2 v3 s1 s2 minimum maximum".split())
decay = C["M"]["decay"]
normal = -e[1], e[0]
half = C["D"]/2
ZERO = I(0)


def exponential(x):
    if x.b <= 0:
        return decay(-x)
    need(x.a >= 0, "unexpected sign")
    return 1/decay(x)


def hull(x, y):
    return I.raw(min(x.a, y.a), max(x.b, y.b))


def positive(x):
    return I.raw(max(x.a, 0), max(x.b, 0))


def scene(h):
    n = s1[1]+(h-s1[2])*77/63
    t = -(1-h.sq()-n.sq()).sqrt(), n, h
    need((77*n+63*h).a > 0 and min(f[2].a for f in (s1,s2,t,v1,v2,v3)) > S//3, "light")
    need(max(sq(a).b for a in (a1,a2,a3)) < I(".42").sq().a, "camera")
    return t


def geometry(r, y, side, j, t, derivatives):
    """One inverse (west) or forward (east) step at the tested point."""
    a, s, v = ((a1,s1,v1),(a2,s2,v2))[j]
    cam = a if side < 0 else a3
    w = add(mul(r+31*side,e),mul(y,normal))
    z = I(0,2)
    for _ in range(9):
        z = 2*decay(sq(add(w,mul(z,cam)))/2048)
    X = add(w,mul(z,cam))
    p = mul(-z/1024,X)
    A, B = 1-dot(p,a), 1-dot(p,a3)
    det = A/B
    l, m, k, b = (f[2]-dot(p,f) for f in (s,v,t,v3))
    need(min(A.a,B.a,l.a,m.a,k.a,b.a) > 0, "fold or dark")
    lam = k/l
    ls = lam*(l+m)/(k+b)
    flat = t[2]/s[2]
    flat_ls = flat*(s[2]+v[2])/(t[2]+v3[2])
    if side < 0:
        beta = minimum(lam,ls)/maximum(flat,flat_ls)/det
    else:
        beta = minimum(flat,flat_ls)*det/maximum(lam,ls)
    delta = side*(2*j-1)*half
    h = delta*z
    alpha = side*I(".0135")
    weight = beta*exponential(alpha*h)
    need(0 < z.a and h.absmax().b < S and sq(X).b < 43**2*S, "field")
    grads = []
    if derivatives:
        for direction in (e,normal):
            dz = dot(p,direction)/(1-dot(p,cam))
            dp = mul(I(-1)/1024,add(mul(dz,X),mul(z,add(direction,mul(dz,cam)))))
            dl, dm, dk, db = (-dot(dp,f) for f in (s,v,t,v3))
            dlog_lam = dk/k-dl/l
            dlog_ls = dlog_lam+(dl+dm)/(l+m)-(dk+db)/(k+b)
            # West selects the minimum, east the maximum. At a possible
            # switch use both slopes, with no differentiability assumption.
            test = side*(lam-ls)
            dlog = (dlog_lam if test.a > 0 else dlog_ls if test.b < 0
                    else hull(dlog_lam,dlog_ls))
            ddet = -dot(dp,a)/A+dot(dp,a3)/B
            dh = delta*dz
            grads.append((dh,side*(ddet-dlog)+alpha*dh))
    return weight, h, grads, beta, det


def ratio(r, y, side, t, derivatives=False):
    """Only for |r|<10. Work with the difference of the two parabolas."""
    den = 100-r.sq()
    value = ZERO
    grad = [ZERO,ZERO]
    for j in (0,1):
        w,h,der,_,_ = geometry(r,y,side,j,t,derivatives)
        loss = h*(2*r+h)/den
        q = positive(1-loss)
        value += w*q.sq()
        for k,(dh,dlog) in enumerate(der):
            dq = -(2*(r+h)*dh+(2*h+2*r*loss if k==0 else ZERO))/den
            grad[k] += w*q*(q*dlog+2*dq)
    return value/2, [a/2 for a in grad]


def edge(r, y, side, t, factor):
    # No division by the tested density, even at a support endpoint.
    left = ZERO
    for j in (0,1):
        w,h,_,_,_ = geometry(r,y,side,j,t,False)
        left += w*positive(100-(r+h).sq()).sq()
    return (left/2-factor*positive(100-r.sq()).sq()).a > 0


def midpoint(x):
    return I.raw((x.a+x.b)//2,(x.a+x.b)//2)


def prove(side, t, strip):
    y = I("-.5",".5") if strip else ZERO
    test_r = I(("3.97" if strip else "3.96") if side<0 else ("-3.22" if strip else "-3.21"))
    witness = ratio(test_r,y.hi(),side,t)[0].log()
    target = witness.lo()-I(".000001")
    factor = exponential(target)
    leaves = {"direct":0, "mean":0, "edge":0}
    stack = [(I(-10,-9),y,0,True),(I(9,10),y,0,True),(I(-9,9),y,0,False)]
    maxdepth = 0
    while stack:
        r,b,depth,outer = stack.pop()
        maxdepth = max(depth,maxdepth)
        need(depth < 55, ("no certificate",side,r.fmt(),b.fmt()))
        split_r = True
        if outer:
            if edge(r,b,side,t,factor):
                leaves["edge"] += 1
                continue
        else:
            val,grad = ratio(r,b,side,t,True)
            if val.a > factor.b:
                leaves["direct"] += 1
                continue
            x0,y0 = midpoint(r),midpoint(b)
            dr,dy = grad[0]*(r-x0),grad[1]*(b-y0)
            center = ratio(x0,y0,side,t)[0]
            if (center+dr+dy).a > factor.b:
                leaves["mean"] += 1
                continue
            split_r = b.a==b.b or dr.absmax().b >= dy.absmax().b
        z = r if split_r else b
        m = midpoint(z).a
        need(z.a < m < z.b, "no further subdivision")
        for piece in (I.raw(z.a,m),I.raw(m,z.b)):
            stack.append((piece,b,depth+1,outer) if split_r else (r,piece,depth+1,outer))
    bounds = I.raw(target.a,witness.b)
    return bounds,dict(inf_log=bounds.fmt(),upper_at=[test_r.fmt()[0],y.hi().fmt()[0]],
                       log_at=witness.fmt(),leaves=leaves,max_depth=maxdepth)


def run():
    out = dict(r213_lf=digest,scale=S,half_baseline=half.fmt(),cases={})
    for label,h in (("0.489",I(".489")),("h1",C["locks"][0])):
        t = scene(h)
        case = dict(height=h.fmt())
        for strip in (False,True):
            key = "strip" if strip else "line"
            both = {}
            total = ZERO
            for side,name in ((-1,"west"),(1,"east")):
                bound,rec = prove(side,t,strip)
                total += bound
                both[name] = rec
                print(label,key,name,bound.fmt(),rec["leaves"],flush=True)
            need(I(".08").b < total.a and total.b < I(".086").a, "verdict")
            both["sum"] = total.fmt()
            case[key] = both
        case["centers"] = {}
        for side,name in ((-1,"west"),(1,"east")):
            records = []
            for j in (0,1):
                w,u,_,beta,jac = geometry(ZERO,ZERO,side,j,t,False)
                records.append(dict(shift=u.fmt(),beta=beta.fmt(),jacobian=jac.fmt(),weighted=w.fmt()))
            case["centers"][name] = dict(terms=records,log_ratio=ratio(ZERO,ZERO,side,t)[0].log().fmt())
        out["cases"][label] = case
    return json.dumps(out,indent=2,sort_keys=True)+"\n"


if __name__ == "__main__":
    need(sys.argv[1:] in ([],["--create"]), "use --create or no arguments")
    result = run()
    file = HERE/"certificate.json"
    if sys.argv[1:]:
        with file.open("x",encoding="ascii",newline="\n") as f:
            f.write(result)
    need(result.encode("ascii")==file.read_bytes().replace(b"\r\n",b"\n"), "receipt mismatch")
    print("verified",sha256(result.encode("ascii")).hexdigest())
