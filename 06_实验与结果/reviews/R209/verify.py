"""R209 independent proof. Reads only the pinned vectors and own dyadic arithmetic."""
import json
import runpy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
arith = runpy.run_path(str(HERE/"dyadic.py"))
D, S, box, hull, log_box, pieces, require = (
    arith[name] for name in ("D", "S", "box", "hull", "log_box", "pieces", "require")
)
F = HERE.parents[2]/"04_月球数据/ratio_geometry/vectors.json"
raw = F.read_bytes()
digest = sha256(raw).hexdigest()
require(digest == "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44", "vectors")
input_views, = [z["views"] for z in json.loads(raw, parse_float=Fraction) if z["k"] == 0]


def plus(x, y, b=1):
    return tuple(a+b*t for a,t in zip(x, y, strict=True))


def dot(x, y):
    return sum(a*b for a,b in zip(x, y, strict=True))


def normsquared(x):
    return sum(a.sq() for a in x)


def unit(x):
    x = tuple(map(box, x))
    r = normsquared(x).root()
    return tuple(a/r for a in x)


def rays():
    s, v = [[unit(x[k]) for x in input_views] for k in ("s", "v")]
    a = [tuple(box(x["v"][i]/x["v"][2]) for i in (0, 1)) for x in input_views]
    a.append(plus(a[0], plus(a[1], a[0], -1), box(".3")))
    v.append(unit((*a[2], 1)))
    up = s[0][2]+v[0][2]-v[2][2]
    north = s[0][1]+77*(up-s[0][2])/63
    s.append((-(1-north.sq()-up.sq()).root(), north, up))
    require(all(normsquared(t).hi < box(".42").sq().lo for t in a), "camera contraction")
    require(all(t[2].lo > box(".35").hi for t in s+v), "positive dot products")
    axis = (box(0), box(63), box(-77))
    require((dot(s[0], axis)-dot(s[2], axis)).lo <= 0 <=
            (dot(s[0], axis)-dot(s[2], axis)).hi, "axis equality")
    return s, v, a


s, v, a = rays()
R = box("-.5").exp()/16
require(R.hi < box(".038").lo and (R*box(".42")).hi < box(".016").lo, "global bounds")
slope = (a[0][1]-a[1][1])/(a[0][0]-a[1][0])
direction = (box(1), slope)
offset = (a[2][0]-a[0][0], a[2][0]-a[1][0])
require(offset[0].hi < 0 < offset[1].lo, "direction signs")
ZERO = box(0)
UNIT_INTERVAL = D(0, S)
TRANSVERSE = D(-S//2, S//2)
ETA = box(".044").exp()


def surface(u, i, sign):
    """Residual certificate. The point used as a seed has no required precision."""
    if sign == 0:
        return ZERO, (ZERO, ZERO)
    require(sign in (-1, 1), "only three surfaces")
    seed = ZERO
    centre = tuple(t.centre() for t in u)
    for _ in range(7):
        loc = plus(centre, a[i], seed)
        seed = ((-normsquared(loc)/2048).exp()*(2*sign)).centre()
    residual = (-normsquared(plus(u, a[i], seed))/2048).exp()*(2*sign) - seed
    radius = arith["ceildiv"](residual.magnitude()*1000, 984)
    lo, hi = sorted((0, sign*2*S))
    z = D(max(lo, seed.lo-radius), min(hi, seed.hi+radius))
    p = tuple(-t*z/1024 for t in plus(u, a[i], z))
    return z, p


def project(u, j, other, tangent=None):
    """Compute an H to B transition and optionally propagate a directional derivative."""
    f, p = surface(u, 2, 1)
    displacement = tuple(k*offset[j] for k in direction)
    old = plus(u, displacement, f)
    g, b = surface(old, j, other)
    dx = offset[j]*(f-g)
    after = plus(u, direction, dx)
    if tangent is None:
        return after, dx, p, b
    df = dot(p, tangent)/(1-dot(p, a[2]))
    dg = dot(b, plus(tangent, displacement, df))/(1-dot(b, a[j]))
    derivative = plus(tangent, displacement, df-dg)
    return after, derivative


def endpoints(c, y, other):
    start = (box(c), y)
    return [project(start, j, other)[1] for j in (0, 1)]


def commutator(c, y, other):
    """Enclose C(y) via its midpoint and an implicit derivative on the entire strip."""
    d = []
    mid_values = []
    for j in (0, 1):
        u, du = project((box(c), y), j, other, (ZERO, box(1)))
        _, dv = project(u, 1-j, other, du)
        d.append(dv[0])
        centre = (box(c), y.centre())
        w, dx, _, _ = project(centre, j, other)
        mid_values.append(dx+project(w, 1-j, other)[1])
    return mid_values[1]-mid_values[0]+(d[1]-d[0])*(y-y.centre())


def intensity(p, light):
    return light[2]-dot(p, light[:2])


def response(j, p):
    """Actual, not flat-normalized, Lambert / Lommel-Seeliger endpoint ratios."""
    top, old = intensity(p, s[2]), intensity(p, s[j])
    lambert = top/old
    return lambert, lambert*(old+intensity(p, v[j]))/(top+intensity(p, v[2]))


def det(j, p):
    # Derivative along the common line at fixed intercept.
    return 1+offset[j]*dot(p, direction)/(1-dot(p, a[2]))


def factor(j, other, c, alpha, x, y):
    u = (box(c)+x, y+slope*x)
    _, dx, p, b = project(u, j, other)
    jac = det(j, p)/det(j, b)
    a_ratio, b_ratio = hull(response(j, p)), hull(response(j, b))
    signed = a_ratio/(b_ratio*jac*(alpha*dx).exp())
    pointwise = a_ratio/b_ratio
    return ((signed if c < 0 else 1/signed)/ETA,
            (pointwise if c < 0 else 1/pointwise)/box(".04").exp())


def band(c, other, alpha, n=32, rows=20, columns=20):
    alpha = box(alpha)
    order = hull(commutator(c, y, other) for y in pieces(TRANSVERSE, n))
    require(order.lo > 0 if c < 0 else order.hi < 0, ("order", c, order))
    edges = endpoints(c, TRANSVERSE, other)
    require(edges[0].hi < 0 < edges[1].lo and
            max(t.magnitude() for t in edges) < 2*S, "left, right, compact")
    # Every actual half has positive area. Supersets use the full range of each end.
    result = dict(c=c, other=other, seed_dx=[t.bounds() for t in endpoints(c, ZERO, other)],
                  seed_C=commutator(c, ZERO, other).bounds(), C=order.bounds(),
                  edge_ranges=[t.bounds() for t in edges], slabs=n, halves=[])
    for j in (0, 1):
        width = edges[1-j]
        window = hull([ZERO, width])
        cells = [factor(j, other, c, alpha, x, y) for x in pieces(window, columns)
                 for y in pieces(TRANSVERSE, rows)]
        worst = min(t.lo for t, _ in cells)
        raw_min = min(t.lo for _, t in cells)
        require(raw_min > S, ("raw min", c, j))
        require(worst > box("1.0015").hi, ("weak cell", c, j, D(worst,worst)))
        result["halves"].append(dict(old=j+1, boxes=len(cells),
                                     ratio_lower=D(worst,worst).bounds(10)[0],
                                     point_lower=D(raw_min,raw_min).bounds(10)[0]))
    return result


def seed_check():
    log_gap = {}
    for j in (0,1):
        flat = hull(response(j, (ZERO, ZERO)))
        out = []
        for sign in (1,-1):
            curve = hull(response(j, (sign*R, ZERO)))
            m = curve/flat if sign == 1 else flat/curve
            require(m.lo > box(".04").exp().hi, "peak")
            # Both lower and upper endpoint uncertainty for the actual minimum.
            def a_min(y):
                return D(min(x.lo for x in y), min(x.hi for x in y))

            def a_max(y):
                return D(max(x.lo for x in y), max(x.hi for x in y))
            b = response(j, (ZERO, ZERO))
            z = response(j, (sign*R, ZERO))
            out.append(log_box(a_min(z)/a_max(b) if sign == 1 else a_min(b)/a_max(z)))
        log_gap[str(j+1)] = out
    return dict(a3=[x.bounds() for x in a[2]], v3=[x.bounds() for x in v[2]],
                t=[x.bounds() for x in s[2]], tau=slope.bounds(),
                offsets=[x.bounds() for x in offset], peak_west_east_log_gap=log_gap)


CASES = [(-29,0,"-.0115"), (34,0,".014"), (-20,-1,"0"), (20,-1,"0")]


def wrong_weight():
    # Strictly inside half j=2, H versus flat on the covered side.
    u = (box(-29)-box(".10"), -box(".10")*slope)
    require(endpoints(-29, ZERO, 0)[0].hi < (-box(".10")).lo, "interior")
    _, dx, p, b = project(u, 1, 0)
    jac = det(1,p)/det(1,b)
    gap = response(1,p)[1]/response(1,b)[1]/jac
    require(gap.hi < box(".04").exp().lo, "constant weight unexpectedly sufficient here")
    weighted = gap/(-box(".0115")*dx).exp()
    require(weighted.lo > ETA.hi, "original weight")
    return dict(no_tilt_log=log_box(gap), nominal_log=log_box(weighted))


def unrestricted_direction():
    # Same old observer 1; reverse both horizontal sun components. Not on either arc.
    opposite = (-s[0][0], -s[0][1], s[0][2])
    axis = (box(0), box(63), box(-77))
    projs = [dot(t,axis) for t in (s[0],s[1],opposite)]
    require(projs[2].hi < 0 < min(projs[0].lo, projs[1].lo), "outside arcs")
    require(box(".48").hi < s[0][2].lo and s[0][2].hi < box(".57").lo
            and (s[0][2]+v[0][2]).lo > box("1.40").hi, "light and view")
    d = box(".10")+2*normsquared(a[0]).root()
    require(d.hi < box(".94").lo, "displacement")
    x = normsquared(s[0][:2]).root()*(32-d)*(-(32+d).sq()/2048).exp()/512
    require(x.lo > box(".0292").hi, "signed illumination")
    lower = 2*box(".0292")*(1/box(".57")-1/box("1.362"))
    require(lower.lo > box(".059").hi, "four-reading separation")
    return dict(axis_products=[t.bounds(9) for t in projs], x_lower=x.bounds(10)[0],
                per_disk_log_lower=lower.bounds(10)[0])


def check():
    return dict(vector_sha256=digest, geometry=seed_check(),
                bands=[band(*inputs) for inputs in CASES], stress_weight=wrong_weight(),
                stress_outside_arc=unrestricted_direction())


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True, indent=2))
