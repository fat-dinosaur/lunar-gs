"""R198. Directed interval arithmetic for synthetic A1. Standard library only."""
from decimal import Context, Decimal as D, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VECTORS = HERE.parents[2] / "04_月球数据/ratio_geometry/vectors.json"
SOURCE = "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44"
DOWN, UP, NEAR = (Context(prec=40, rounding=r) for r in (ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN))


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


class I:
    """Finite closed decimal intervals. Inputs limited to integers, strings and Decimal."""
    __slots__ = "a", "b"

    def __init__(self, a, b=None):
        if isinstance(a, I) and b is None:
            self.a, self.b = a.a, a.b
            return
        if isinstance(a, float) or isinstance(b, float):
            raise TypeError("binary float input")
        self.a, self.b = D(a), D(a if b is None else b)
        check(self.a.is_finite() and self.b.is_finite() and self.a <= self.b, "bad endpoints")

    def __neg__(self):
        return I(self.b.copy_negate(), self.a.copy_negate())

    def __add__(self, other):
        other = I(other)
        return I(DOWN.add(self.a, other.a), UP.add(self.b, other.b))

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-I(other))

    def __rsub__(self, other):
        return I(other) + (-self)

    def __mul__(self, other):
        other = I(other)
        pairs = [(x, y) for x in (self.a, self.b) for y in (other.a, other.b)]
        return I(min(DOWN.multiply(*p) for p in pairs), max(UP.multiply(*p) for p in pairs))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = I(other)
        check(other.a > 0, "only positive denominators")
        return self * I(DOWN.divide(D(1), other.b), UP.divide(D(1), other.a))

    def __rtruediv__(self, other):
        return I(other) / self

    def __abs__(self):
        if self.a >= 0:
            return self
        if self.b <= 0:
            return -self
        return I(0, max(self.a.copy_abs(), self.b))

    def sq(self):
        a = abs(self)
        return a * a

    def mono(self, fn):
        # Decimal ln, exp and sqrt are correctly rounded to nearest. Expand by one step.
        return I(NEAR.next_minus(fn(self.a)), NEAR.next_plus(fn(self.b)))

    def root(self):
        check(self.a >= 0, "negative radicand")
        if self.a == 0:
            return I(0, NEAR.next_plus(NEAR.sqrt(self.b)))
        return self.mono(NEAR.sqrt)

    def log(self):
        check(self.a > 0, "log domain")
        return self.mono(NEAR.ln)

    def exp(self):
        return self.mono(NEAR.exp)

    def fmt(self, places=12):
        step = D(f"1e-{places}")
        return [str(DOWN.quantize(self.a, step)), str(UP.quantize(self.b, step))]


def norm(v):
    return sum(x.sq() for x in v).root()


def unit(x):
    v = tuple(map(I, x))
    n = norm(v)
    return tuple(a/n for a in v)


def central():
    raw = VECTORS.read_bytes()
    check(sha256(raw).hexdigest() == SOURCE, "unrecognized geometry")
    c, = [row["views"][0] for row in json.loads(raw, parse_float=D) if row["k"] == 0]
    return unit(c["s"]), unit(c["v"])


S, V = central()
M = I(63**2 + 77**2).root()
D0 = (63*S[1] - 77*S[2])/M
R = I("-.5").exp()/16


def by_east(x):
    g = (1 - x.sq() - D0.sq()).root()
    return x, (63*D0 + 77*g)/M, (63*g - 77*D0)/M


def by_up(h):
    y = S[1] + 77*(h-S[2])/63
    return -(1 - h.sq() - y.sq()).root(), y, h


def slope_coeff(j, offset=False):
    x, y, u = (tuple(a+b for a, b in zip(j, V)) if offset else j)
    return x/u, y/u


def width(j):
    return ((S[2]+V[2])/(j[2]+V[2])).log()


def radial(j):
    """Enclose |log R_LS(p) - log R_LS(0)| on the entire gradient disk."""
    a, b = slope_coeff(S), slope_coeff(j)
    c, d = slope_coeff(S, True), slope_coeff(j, True)
    linear = R * norm(tuple(a[i]-b[i]-c[i]+d[i] for i in (0, 1)))

    def entry(i, k):
        return a[i]*a[k]-b[i]*b[k]-c[i]*c[k]+d[i]*d[k]

    xx, yy, xy = entry(0, 0), entry(1, 1), entry(0, 1)
    quadratic = R.sq() * (abs(xx+yy) + norm((xx-yy, 2*xy))) / 4
    rem = I(0)
    for r in (a, b, c, d):
        z = R*norm(r)
        rem += z.sq()*z/(3*(1-z))
    return linear + quadratic + rem


def half_defect(x):
    t = by_east(x)
    return radial(t) - abs(width(t))/2


def drift(x):
    """Lipschitz bound for a difference of two log responses in the second lamp."""
    j = by_east(x)
    g = (1 - x.sq() - D0.sq()).root()
    speed = abs(x)/g
    vertical = 63*speed/M
    horizontal = norm((I(1), 77*speed/M))
    def term(offset):
        size = norm(slope_coeff(j, offset))
        denominator = j[2]+V[2] if offset else j[2]
        return R*(horizontal+vertical*size)/(denominator*(1-R*size))

    return term(False) + term(True) + vertical/(j[2]+V[2])


def arc():
    limit = -by_up(I(".35"))[0]
    cover = I(".816")
    check(limit.b < cover.a and D0.a > 0, "arc coverage")
    check(by_east(cover)[2].a > R.b, "overhang must be illuminated")
    todo = [(-cover, cover)]
    worst, cost, cells = None, None, 0
    while todo:
        left, right = todo.pop()
        x = I(left.a, right.b)
        mid, radius = (left+right)/2, (right-left)/2
        check(mid.a == mid.b and radius.a == radius.b, "exact bisection")
        q = half_defect(x)
        burden = I(max(D(0), q.b))/2 + radius*drift(x)
        if q.b >= D(".0399") or burden.b >= D(".01999"):
            check(radius.a > D("1e-8"), "unresolved east interval " + str(x.fmt()))
            todo += [(left, mid), (mid, right)]
            continue
        cells += 1
        if worst is None or q.b > worst[0]:
            worst = q.b, x.fmt()
        if cost is None or burden.b > cost[0]:
            cost = burden.b, x.fmt()

    return dict(east_limit=limit.fmt(), cover=cover.fmt(), cells=cells,
                half_defect_upper=I(worst[0]).fmt()[1], critical_cell=worst[1],
                second_gap_upper=I(cost[0]).fmt()[1], max_burden_cell=cost[1],
                randomized_lower=(1/I(2*cells)).fmt()[0])


def hull(*values):
    return I(min(x.a for x in values), max(x.b for x in values))


def inc(j, p, q):
    return j[2]-j[0]*p-j[1]*q


def log_ratios(j, p, q):
    """Pure L, pure LS. Positive denominator-interval checks are implicit."""
    a, b, e = (inc(light, p, q) for light in (S, j, V))
    return (b/a).log(), ((1+e/a)/(1+e/b)).log()


def same_mix(j, p, q):
    """Enclose log ratio change when the two mixture coefficients are proportional."""
    e = inc(V, p, q)

    def rel(light):
        i = inc(light, p, q)
        return hull(i/(light[2]*(1+p.sq()+q.sq()).root()),
                    (1+V[2]/light[2])/(1+e/i))

    return (rel(j)/rel(S)).log()


def east_min(x0, x1, north):
    # x exp(-x^2/2048) has a single maximum on x >= 0.
    values = [x*(-(x.sq()+north.sq())/2048).exp()/512 for x in (x0, x1)]
    return I(min(x.a for x in values), min(x.b for x in values))


P = I(".03781", ".037909")
Q = I("-.001629", ".001629")


def geometry():
    a = norm(V[:2])/V[2]
    delta = I(".5")+2*a
    check(a.b < D(".382") and (a*R).b < 1 and delta.b < D("1.32"), "view")
    lo = east_min(I("30.68"), I("33.32"), I("1.32"))
    hi = I("1.32")*(-I("30.68").sq()/2048).exp()/512
    check(P.a < lo.a and R.b < P.b and hi.b < Q.b, "footprint")
    return dict(view=a.fmt(), displacement=delta.fmt(), radius=R.fmt(),
                abs_east_lower=lo.fmt()[0], abs_north_upper=hi.fmt()[1])


def paired():
    j = by_east(I("-.75"))
    k = by_east(I(".75"))
    J = j[2]-j[1]*Q
    x = I(".75")*P
    e = hull(inc(V, P, Q), inc(V, -P, Q))
    check(J.a > x.b and e.a > 0, "sun pair")
    one = 2*x*e/(J*(J+e)-x.sq())
    check(one.a > D(".04"), "free pair")
    for sg in (-1, 1):
        a, b = (inc(light, sg*P, Q) for light in (j, k))
        check((sg*((1+e/b)/(1+e/a)).log()).a > D(".04"), "direct check")
    return dict(up=j[2].fmt(), north=k[1].fmt(), single_lower=one.fmt()[0],
                contrast_lower=(2*one).fmt()[0])


def calibrated():
    j = by_east(I("-.53"))
    base = log_ratios(j, I(0), I(0))[1]
    check(width(j).a > 0, "LS must be upper endpoint")
    spans = []
    for sign in (1, -1):
        cells = []
        for k in range(-8, 8):
            q = I(k, k+1) * I(Q.b) / 8
            cells += list(log_ratios(j, sign*P, q))
        spans.append(hull(*cells)-base)
    # Upper side exceeds every physically flat ratio. The opposite side does not.
    check(spans[0].a > D(".042") and spans[1].b < 0, "calibrated discriminator")

    t = by_east(I("-.75"))
    a, b = slope_coeff(S), slope_coeff(t)
    w = width(t)
    g = w.exp()
    l_margin = g-1-R*norm([g*x-y for x, y in zip(a, b)])
    s_margin = w-radial(t)
    only_ls = log_ratios(t, P, Q)[1] - log_ratios(t, I(0), I(0))[1]
    check(l_margin.a > 0 and s_margin.a > 0 and only_ls.a > D(".04"), "known counterpair")
    return dict(minus_053=dict(up=j[2].fmt(), flat_log_max=base.fmt(),
                               positive=spans[0].fmt(), negative=spans[1].fmt()),
                minus_075=dict(width=w.fmt(), L_slack=l_margin.fmt(), LS_slack=s_margin.fmt(),
                               pure_LS_rise=only_ls.fmt()))


def grazing():
    h = I(".038", ".096")
    j = by_up(h)
    shift = I(".03695")
    a, b, e = I(".5396"), I(".5699"), I(".9476")
    check(h.a > R.b and j[1].a > 0 and j[0].b < 0, "grazing arc")
    check((-j[0]*P-j[1]*Q).a > shift.b, "horizontal component")
    check(inc(S, P, Q).b < a.a and inc(S, -P, Q).a > b.b and
          inc(V, -P, Q).a > e.b, "low angles")
    check(inc(j, hull(-P, P), Q).b < inc(S, hull(-P, P), Q).a, "L below LS")
    check((S[2]+V[2]).b < D("1.489") and V[2].a > D(".93421"), "flat")
    deriv = -2*shift/(h.sq()-shift.sq()) + 1/(h-shift+e) + 1/(h+I(".93421"))
    check(deriv.b < 0, "monotonicity")
    u = I(h.b)
    curve = (u+shift)/(u-shift)*(b/a)*(u-shift+e)/(b+e)
    flat = I("1.489")/(u+I(".93421"))
    gap = (curve/flat).log()
    check(gap.a > D(".08"), "grazing discriminator")
    return dict(north=j[1].fmt(), abs_east=abs(j[0]).fmt(), derivative_upper=deriv.fmt()[1],
                curve_at_096_lower=curve.fmt()[0], flat_at_096_upper=flat.fmt()[1],
                gap_lower=gap.fmt()[0])


def common_mix():
    t = by_east(I("-.75"))
    n = 12
    x, y = I("9.2"), I("1.11")
    check((4*n*abs(V[0])/V[2]).b < (2*x).a and (4*n*abs(V[1])/V[2]).b < y.a,
          "world orbit")
    lower = east_min(32-x, 32+x, y)
    p = I(lower.a, R.b)
    q = I(-1, 1)*y/512
    results = {}
    for label, pp, qq, correction in (("world", p, q, width(t)/n), ("ray", P, Q, I(0))):
        pos, neg = (same_mix(t, sign*pp, qq) for sign in (1, -1))
        guarantee = 2*(I(min(pos.a, (-neg).a))-correction)
        check(guarantee.a > D(".08"), "shared " + label)
        results[label] = dict(east=pp.fmt(), north=qq.fmt(), pos=pos.fmt(), neg=neg.fmt(),
                              contrast_lower=guarantee.fmt()[0])
    return results


def mirror():
    """Close-to-tight necessity from two actual points X=(+-32,0)."""
    t = (-S[0], S[1], S[2])
    def gap(p):
        L, LS = log_ratios(t, p, I(0))
        return hull(L, LS)
    compulsory = (I(gap(R).a)-I(gap(-R).b))/4
    J, x = S[2]-S[1]*Q, S[0]*P
    e = hull(inc(V, P, Q), inc(V, -P, Q))
    one = 2*x*e/(J*(J+e)-x.sq())
    check(one.a > D(".036") and compulsory.a > D(".018"), "near transition")
    return dict(point_distance_lower=compulsory.fmt()[0], footprint_epsilon_strict=(one/4).fmt()[0])


def certify():
    return dict(source=SOURCE, geometry=geometry(), arc=arc(), paired=paired(),
                calibrated=calibrated(), grazing=grazing(), common=common_mix(), mirror=mirror())


if __name__ == "__main__":
    text = json.dumps(certify(), indent=2, sort_keys=True, allow_nan=False)+"\n"
    output = HERE / "bounds.json"
    if sys.argv[1:] == ["--check"]:
        check(output.read_text(encoding="utf8") == text, "stored certificate differs")
        print("R198 certificate verified")
    elif sys.argv[1:] == ["--write"]:
        output.write_text(text, encoding="utf8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("use --write, --check, or no flags")
    else:
        print(text, end="")
