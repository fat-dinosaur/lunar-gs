"""Independent R199 certificate. Exact rationals, no R196 code or result input."""
import hashlib
import json
from fractions import Fraction as F
from math import comb, factorial, isqrt, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = (ROOT / "04_月球数据/ratio_geometry/vectors.json").read_bytes()
DIGEST = hashlib.sha256(RAW).hexdigest()


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


require(DIGEST == "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44", "geometry")
A1, = [r["views"][0] for r in json.loads(RAW, parse_float=F) if r["k"] == 0]
s, v = A1["s"], A1["v"]
D = 63**2 + 77**2
k = 63*s[1] - 77*s[2]
C, B = F(".9997872175453887"), F(".010049254735966653")
R = F(".03790816623204")
GUARD = F("1e-10")


def exp11(x):
    # Taylor remainder has sign x^12.
    return sum(x**j / factorial(j) for j in range(12))


def exp_hi(x):
    require(0 <= x < 1, "exponential tail")
    return exp11(x) + 2*x**12 / factorial(12)


def check_constants():
    for a in (s, v):
        require(abs(sum(x*x for x in a)-1) < F("1e-14"), "normalization")
    require(0 < k < 3 and D == 9898, "axis")
    for x, sq in ((C, 1-k*k/D), (B, (1-k*k/D)/D)):
        require((x-F("1e-15"))**2 < sq < (x+F("1e-15"))**2, "radicals")
    h = -F(1, 2)
    z = sum(h**j / factorial(j) for j in range(21))
    require(F(".03790816623203") < (z+h**21/factorial(21))/16 < z/16 < R, "slope")
    require(lamp(F(".53"))[2] / (1+F(".53")**2) < F(".34"), "arc end")
    require(lamp(F(".53"))[2] / (1+F(".53")**2) > F(".33"), "arc minimum")


def lamp(q):
    # Representative t times (1+q^2), not rounded to a unit vector again.
    w = 1+q*q
    return 2*C*q, 63*k*w/D+77*B*(1-q*q), -77*k*w/D+63*B*(1-q*q)


def mul(l, r):
    # Affine * affine in (p_E,p_N), in order 1, x, y, x², xy, y².
    a, b, c = l
    d, e, f = r
    return a*d, a*e+b*d, a*f+c*d, b*e, b*f+c*e, c*f


def times(u, z):
    return tuple(x*z for x in u)


def plus(u, v):
    return tuple(a+b for a,b in zip(u, v, strict=True))


def incident(a):
    return a[2], -a[0], -a[1]


def ratios(q):
    w = 1+q*q
    S, E, T = map(incident, (s, v, lamp(q)))
    one = (1, 0, 0)
    return {"L": (mul(T, one), mul(S, (w, 0, 0))),
            "LS": (mul(T, plus(S, E)), mul(S, plus(T, times(E, w))))}


def inverse_bernstein():
    # Exact change of basis from 5 evaluations, never a sampled sign test.
    mat = [[F(comb(4, i) * j**i * (4-j)**(4-i), 256) for i in range(5)]
           + [F(i == j) for i in range(5)] for j in range(5)]
    for i in range(5):
        mat[i] = [x/mat[i][i] for x in mat[i]]
        for j in range(5):
            if j != i:
                mat[j] = [x-mat[j][i]*y for x, y in zip(mat[j], mat[i], strict=True)]
    require(all(row[:5] == [int(i == j) for i in range(5)]
                for j, row in enumerate(mat)), "basis")
    return [row[5:] for row in mat]


CHANGE = inverse_bernstein()


def disk_majorant(poly):
    # Multiply by common denominator. Search for a multiplier. Its optimality
    # is immaterial: positivity of W and the final sign alone certify the bound.
    d = lcm(10**16, *(x.denominator for x in poly))
    a, b, c, u, m, v2 = [int(x*d) for x in poly]
    r, t = R.numerator, R.denominator

    def solve(lam):
        i, j = 2*(lam-u), 2*(lam-v2)
        det = i*j-m*m
        if i <= 0 or det <= 0:
            return None
        x, y = j*b+m*c, i*c+m*b
        if (x*x+y*y)*t*t > (r*det)**2:
            return None
        return (x, y, det)

    low, high = -1, 1+abs(u)+abs(v2)+abs(m)+32*(abs(b)+abs(c))
    require(solve(high) is not None, "multiplier bracket")
    while high-low > 1:
        z = (low+high)//2
        if solve(z) is None:
            low = z
        else:
            high = z
    x, y, det = solve(high)
    return (a+high*R*R+F(b*x+c*y, 2*det))/d


def check_segment(left, right, curve, flat, reverse, bound):
    # Bound log(r_curve / r_flat), or the reciprocal if reverse.
    rate = exp11(bound-GUARD)
    samples = []
    for j in range(5):
        values = ratios(left+(right-left)*j/4)
        n, d = values[curve]
        fn, fd = values[flat]
        a, b = times(n, fd[0]), times(d, fn[0])
        if reverse:
            a, b = b, a
        samples.append(plus(a, times(b, -rate)))
    controls = [[sum(a*b for a,b in zip(row, col, strict=True))
                 for col in zip(*samples, strict=True)] for row in CHANGE]
    return max(disk_majorant(poly) for poly in controls)


# P and N upper bounds for a pure LS curved world. On each band P+N < .08.
BANDS = [
    ("-.53", "-.46", ".090", "-.015", "L"),
    ("-.46", "-.4", ".071", ".002", "L"),
    ("-.4", "-.335", ".061", ".014", "L"),
    ("-.335", "-.28", ".051", ".026", "L"),
    ("-.28", "-.25", ".044", ".034", "L"),
    ("-.25", "-.228", ".040", ".039", "L"),
    ("-.228", "-.14", ".039", ".039", "LS"),
    ("-.14", ".23", ".034", ".034", "LS"),
    (".23", ".38", ".020", ".020", "L"),
    (".38", ".53", ".046", ".020", "L"),
]
# For P allowing both curved laws, a single law suffices within each band.
SWITCH = "-.29152692255"
SHARP = [
    ("-.53", SWITCH, "L"), (SWITCH, "-.14", "LS"),
    ("-.14", ".38", "LS"), (".38", ".53", "L"),
]


def all_arc():
    rows = []
    start = F("-.53")
    edge = start
    for left, right, a, b, law in BANDS:
        x, y, p, n = map(F, (left, right, a, b))
        require(x == edge < y and p+n < F(".08") and n < F(".04"), "LS cover")
        edge = y
        for rev, flat, cap in ((False, "LS", p), (True, law, n)):
            m = check_segment(x, y, "LS", flat, rev, cap)
            rows.append([left, right, "N" if rev else "P", "LS", flat,
                         str(cap), -((-m*10**13)//1)])
    require(edge == -start, "last LS endpoint")
    edge = start
    for left, right, law in SHARP:
        x, y = map(F, (left, right))
        require(x == edge < y, "mixture cover")
        edge = y
        cap = F(".04362419")
        require(cap < F(".04")+2*F(".0018121"), "target")
        m = check_segment(x, y, law, "LS", False, cap)
        rows.append([left, right, "P", law, "LS", str(cap), -((-m*10**13)//1)])
    require(edge == -start, "last mixed endpoint")
    return rows


def radical(x):
    scale = 10**22
    y = isqrt(x.numerator*scale**2 // x.denominator)
    return F(y, scale), F(y+1, scale)


def sun_box(east):
    # At fixed east, t_N=63k/D+77u, t_U=-77k/D+63u. k is from unit s.
    lo, hi = k-F("2e-12"), k+F("2e-12")
    r = radical((1-east**2-hi**2/D)/D)[0]
    t = radical((1-east**2-lo**2/D)/D)[1]
    return (63*lo/D+77*r, 63*hi/D+77*t), (-77*hi/D+63*r, -77*lo/D+63*t)


def outward(x, up, scale=10**13):
    return -((-x*scale)//1) if up else (x*scale)//1


def one_new():
    guard = F("1e-14")
    east = -F(".53726844")
    (ny,Ny),(tz,Tz) = sun_box(east)
    require(Tz < s[2]-guard and tz > F(".51"), "sun order")
    dx, dy = s[0]-east, s[1]-Ny
    lx, ly = dx-guard, dy-guard
    ux, uy = dx+guard, s[1]-ny+guard
    require(min(lx,ly) > 0, "positive components")
    low = radical(lx*lx+ly*ly)[0]
    high = radical(ux*ux+uy*uy)[1]
    require(F(".971") < low <= high < F(".972"), "slope projection")
    tilt = F(".04637")
    angle = max(abs(ly/ux-tilt), abs(uy/lx-tilt))
    require(angle < F(".000013"), "direction")
    err = s[2]+guard-tz-low*F(".03790816623203")
    require(0 < err < F("5e-10"), "near tangency")
    # The largest flat ratio is LS. Avoid cancellation assumptions by boxing.
    flat = (Tz/(s[2]-guard))*(s[2]+v[2]+2*guard)/(tz+v[2]-guard)
    require(F(".9573") < flat < F(".957313708"), "flat cap")
    require(s[2]-guard-F(".84")*R > F(".522"), "S lower")
    require(s[2]+guard+F(".84")*R < F(".587"), "S upper")
    require(Tz+F(".86")*R < F(".551"), "T upper")
    require(v[2]-guard-F(".36")*R > F(".920"), "E lower")
    require(1-tz**2 < F(".86")**2 and
            1-(s[2]-guard)**2 < F(".84")**2 and
            1-(v[2]-guard)**2 < F(".36")**2 and
            F(".36")/(v[2]-guard) < F(".41"), "horizontal bounds")
    other = F("2.14")/32
    require(F(".03790816623203")*(1-other)*(1-other-other**2/2) > F(".032"),
            "opposite sign")
    require(1-(s[2]-guard-Tz+F(".03")*low)*F(".920") /
            (F(".587")*(F(".551")+F(".920"))) < F(".930"), "opposite ratio")
    out = []
    for rad, h in (("0", ".0018120"), (".50", ".00180")):
        u = F(rad)/(32*(1-F(".41")*R)) + angle
        loss = u*u/2*(1+1/(1-u))
        require(u < F(".016") and loss < 1, "position loss")
        ratio = 1-(err+high*R*loss)/F(".522")
        rival = flat*exp_hi(F(".04")+2*F(h))
        require(ratio > rival, "insufficient separation")
        out.append([rad, h, outward(ratio, False), outward(rival, True)])
    return out


def two_new():
    (ny, Ny), (tz, Tz) = sun_box(F("-.75"))
    require(0 < ny < Ny < F(".525") and F(".402") < tz < Tz < F(".403"), "pair")
    d = F("1.32")
    require(d == F(".50")+2*F(".41"), "footprint")
    p = (32-d)/512*exp11(-(32+d)**2/2048)
    require(p > F(".0348"), "east slope")
    # No exponential needed for p_N.
    j = Tz+Ny*d/512
    e, x = F(".920"), F(".75")*F(".0348")
    require(tz-Ny*d/512 > F(".75")*R, "illuminated")
    ratio = (j+x)*(j+e-x)/((j-x)*(j+e+x))
    require(ratio > exp_hi(F(".08")), "pair gap")
    return outward(ratio, False)


def certificate():
    check_constants()
    rows = all_arc()
    require(all(row[-1] < 0 for row in rows), "disk majorant failed")
    return dict(vector_sha256=DIGEST, scale=10**13, arc=rows,
                point_and_disk=one_new(), two_new_lower=two_new())


if __name__ == "__main__":
    print(json.dumps(certificate(), ensure_ascii=True, indent=2))
