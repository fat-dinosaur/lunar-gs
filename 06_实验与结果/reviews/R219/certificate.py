"""R219: outward vertex bounds plus a global interpolation remainder."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import math
import runpy
import sys

HERE = Path(__file__).resolve().parent
source = HERE.parent / "R213/cycles.py"
lib = runpy.run_path(str(source))
I, S, need, ln, a1, a2, a3, e, locks, s1, s2, v1, v2, v3 = (
    lib[k] for k in "I S need ln a1 a2 a3 e locks s1 s2 v1 v2 v3".split())
decay = lib["M"]["decay"]
perp = (-e[1], e[0])
tu = locks[0]
tn = s1[1]+(tu-s1[2])*77/63
sun = (s1, s2, (-(1-tu.sq()-tn.sq()).sqrt(), tn, tu))
views = (v1, v2, v3)


def dot(x, y):
    return x[0]*y[0]+x[1]*y[1]


def rotate(v):
    return dot(v, e), dot(v, perp)


def axis(v):
    return rotate((v[0]/v[2], v[1]/v[2]))


a = list(map(rotate, [a1, a2, a3]))
b = list(map(axis, sun))
w = [axis([x+y for x, y in zip(u, v)]) for u, v in zip(sun, views)]
g = [w[1][i]-b[1][i]-w[0][i]+b[0][i] for i in (0, 1)]
scale = I(1)/(-2048*dot(g, [a[0][k]-a[1][k] for k in (0, 1)]))
for vectors, limit in [(a, ".42"), (b, "1.8"), (w, ".8")]:
    need(all(dot(u, u).b < I(limit).sq().a for u in vectors), "norm")
need(all(dot((x[0]-y[0], x[1]-y[1]), (x[0]-y[0], x[1]-y[1])).b
         < I("1.20").sq().a for x, y in zip(b, w)), "response")
need((2*scale*dot(g, g)).b < I(".00056").a, "F Hessian")

# Machin formula. Atan series bounded by adjacent partial sums.
def atan_inv(n):
    from fractions import Fraction
    t = sum(Fraction((-1)**i, (2*i+1)*n**(2*i+1)) for i in range(16))
    return I(t, t+Fraction(1, 33*n**33))


K = (16*atan_inv(5)-4*atan_inv(239))/64
C, Y, shift, gain = I(".032"), I(23), I("-.30"), I(".000769")
ONE, TWO, EIGHT = I(1), I(2), I(8)
DEN = I(1024)
DIV = I(16384)
factors = [I(2*k*(2*k+1)) for k in range(15, 0, -1)]
need(37**33*S < 10**33*math.factorial(33), "sin remainder")


def sine(x):
    need(x.absmax().b <= 37*S//10, "sine domain")
    u = -x.sq()
    # Degree 31. Conserve an extra unit at both ends.
    lo = hi = S
    for factor in factors:
        need(lo > 0, "sin inner sign")
        lo, hi = S+u.a*hi//(factor.a), S-((-u.b*lo)//(factor.a))
    v = x*I.raw(lo, hi)
    return I.raw(v.a-1, v.b+1)


def sixth_floor(n):
    # Float only initializes an integer bracket, the returned floor is proven.
    t = int(n**(1/6))
    while t**6 > n:
        t -= 1
    while (t+1)**6 <= n:
        t += 1
    return t


def sixth(x):
    return I.raw(sixth_floor(x.a*S**5), sixth_floor(x.b*S**5)+1)


def exp_neg(x):
    return decay(x/EIGHT).sq().sq().sq()


def material(x, y, original=False):
    quadratic = scale*(g[0]*x+g[1]*y).sq()
    if original:
        val = exp_neg(y.absmax()/10) if y.a == y.b else None
        need(y.a*y.b >= 0, "sign")
        mag = -y if y.b <= 0 else y
        if val is None:
            val = exp_neg(mag/10)
        weight = I(".7")*(ONE-val)/(ONE+val)
        if y.b <= 0:
            weight = -weight
    else:
        u = (y/Y).sq()
        weight = C*y/sixth(ONE+u.sq()*u)
    return quadratic+weight*sine(K*x)


def at(x, y, original=False, offset=shift):
    z = TWO*decay((x.sq()+y.sq())/DIV).sq().sq().sq()
    p = (-x*z/DEN, -y*z/DEN)
    f, r = [], []
    for j in range(3):
        u = x-a[j][0]*z
        v = y-a[j][1]*z
        if j == 2:
            v += offset
        f.append(material(u, v, original))
        r.append(ln((ONE-dot(b[j], p))/(ONE-dot(w[j], p))))
    return f, r


def witness():
    rows = []
    for sign in (1, -1):
        bounds = []
        for x, y in (("-23.75", "-14.75"), ("24.75", "-14")):
            f, r = at(I(x), I(y), True, shift*sign)
            m = [u-v for u, v in zip(r, f)]
            bounds.append([m[2]-m[0], m[2]-m[1]])
        width = bounds[0][0]-bounds[1][1]
        need(width.a > I(".08").b, "original exclusion")
        rows.append(dict(shift=(shift*sign).fmt(), west31=bounds[0][0].fmt(),
                         east32=bounds[1][1].fmt(), lower_diameter=(width/2).fmt()))
    return rows


def diam(vals):
    return max(x.b for x in vals)-min(x.a for x in vals)


@lru_cache(maxsize=150000)
def vertex(i, j):
    x, y = I.raw(i*S//64, i*S//64), I.raw(j*S//64, j*S//64)
    f, r = at(x, y)
    r[2] += gain
    return (diam([v-u for u, v in zip(f, r)]), diam(r),
            max(u.b for u in f), material(x, y).a)


def certify():
    counts = Counter()
    cap_cells = 0
    worst = 0
    lower = S
    bound = I(".03996").a
    switch = I("1.104").a
    stack = [(-72*64, -72*64, 144*64)]
    while stack:
        i, j, h = stack.pop()
        corners = [vertex(i+u, j+v) for u in (0, h) for v in (0, h)]
        # Bound each pair separately, use its largest corner envelope.
        # Common pure second derivative bound 0.016, interpolation error h_m^2/250.
        err = (S*h*h+250*4096-1)//(250*4096)
        raw, photo, top = [max(c[k] for c in corners)+err for k in range(3)]
        low = min(c[3] for c in corners)-err
        clip = top > switch
        full = max(raw, photo) if clip else raw
        if full <= bound and low >= -51*S//100:
            counts[h] += 1
            worst = max(worst, full)
            lower = min(low, lower)
            cap_cells += int(clip)
        else:
            need(h % 2 == 0, (i, j, h, full, low))
            h //= 2
            stack.extend((i+u, j+v, h) for u in (0, h) for v in (0, h))
    need(sum(n*h*h for h, n in counts.items()) == (144*64)**2, "area")
    return dict(side_m=144, scale=S, step_in_64ths=dict(sorted(counts.items())),
                cells=sum(counts.values()), tested_clip=cap_cells,
                upper_units=worst, floor_units=lower)


def main():
    data = dict(source_sha256=sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                h1=tu.fmt(), original=witness(), repaired=certify())
    result = json.dumps(data, indent=2)+"\n"
    path = HERE/"certificate.json"
    if sys.argv[1:] == ["--create"]:
        with path.open("x", encoding="ascii", newline="") as fp:
            fp.write(result)
    need(result == path.read_text("ascii"), "replay")
    print(result)


if __name__ == "__main__":
    main()
