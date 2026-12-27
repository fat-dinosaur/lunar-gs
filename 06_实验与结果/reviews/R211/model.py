"""A geometry, explicit R204 targets, and the allowed third-light arc."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"R194"))
from scalar import I, D, number as n, unit, dot

EPS = n(".01")
R = n("-.5").exp()/16


def add(x, y):
    return tuple(a+b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def mul(c, x):
    return tuple(c*a for a in x)


def low(x):
    return I(x.lo, x.lo)


def high(x):
    return I(x.hi, x.hi)


def absolute(x):
    return I(max(0, x.lo, -x.hi), max(x.hi, -x.lo))


def norm(x):
    return sum(absolute(a)**2 for a in x).sqrt()


def largest(*xs):
    return I(max(x.lo for x in xs), max(x.hi for x in xs))


def axis(x):
    return (x[0]/x[2], x[1]/x[2])


def load():
    raw = (HERE.parents[2]/"04_月球数据"/"ratio_geometry"/"vectors.json").read_bytes()
    assert sha256(raw).hexdigest() == "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44"
    row, = [r for r in json.loads(raw, parse_float=F) if r["k"] == 0]
    return [tuple(unit(tuple(map(n, cam[key]))) for cam in row["views"]) for key in ("s", "v")]


SUN, VIEW = load()
A1, A2 = map(axis, VIEW)
A3 = mul(n(".5"), add(A1, A2))
V3 = unit((*A3, n(1)))
CAM = (A1, A2, A3)
D1, D2 = [s[2]+v[2] for s, v in zip(SUN, VIEW)]
assert D1.hi < D2.lo and (D2/D1).log().hi < EPS.lo*2
LOCK = (D1+D2)/2-V3[2]
DIRECTION = sub(A1, A2)
K = n(77)/63
OFFSET = SUN[0][1]-K*SUN[0][2]
HMAX = ((1+K*K-OFFSET*OFFSET).sqrt()-K*OFFSET)/(1+K*K)
assert OFFSET.lo > 0


def light(h):
    y = K*h+OFFSET
    q = 1-y*y-h*h
    assert q.hi >= 0
    return -I(max(0, q.lo), q.hi).sqrt(), y, h


def factors(s, v):
    return axis(s), axis(add(s, v))


OLD = [factors(s, v) for s, v in zip(SUN, VIEW)]
G = sub(sub(*OLD[0]), sub(*OLD[1]))  # g = (w2-b2)-(w1-b1)
DEN = -1024*dot(G, DIRECTION)
assert DEN.lo > 0


def H(x):
    return mul(dot(G, x)/DEN, G)


def target(x):
    return dot(x, H(x))/2


LINEAR = [mul(-1024, H(sub(a, A3))) for a in (A1, A2)]
QUAD = [target(a)-target(A3) for a in (A1, A2)]
assert min(x.lo for x in QUAD) > 0


def photo(pair, m):
    b, w = pair
    return ((1+dot(b, m))/(1+dot(w, m))).log()


def flat(h):
    d = h+V3[2]
    return -EPS-largest(n(0), (D1/d).log()), EPS+largest(n(0), (d/D2).log())


def old_checks():
    q = max(high(norm(x)).hi for pair in OLD for x in pair)
    assert q < 2*D
    remainder = n(0)
    for j in range(2):
        a, b = OLD[0][j], OLD[1][j]
        z = R*largest(norm(a), norm(b))
        remainder += R*norm(sub(a, b))*z/(1-z)
    delta = remainder+4*absolute(QUAD[0]-QUAD[1])
    delta.bound("0", ".000714")
    field = (sum(absolute(x)*66 for x in G)**2)/(2*DEN)
    assert all(norm(a).hi < n(".42").lo for a in CAM)
    bright = largest(*(R*norm(sub(b, w))/(1-R*largest(norm(b), norm(w))) for b, w in OLD))
    hill = (field+2*(EPS+bright)).exp()
    plane = D2*(field+2*EPS).exp()
    hill.bound(1, "4.4")
    plane.bound(1, "6.1")
    return dict(D1=D1, D2=D2, v3U=V3[2], a3E=A3[0], a3N=A3[1], lock=LOCK, arc_max=HMAX,
                old_osc=delta, F66=field, old_r=bright, hill_ratio=hill, plane_ratio=plane)
