"""R106. Directed, integer-only proof for the half-step optimum. See PATH.md."""
from dataclasses import dataclass
from functools import cache
from math import comb, isqrt
from pathlib import Path
import json
import sys

S = 10**130
N = 120
SEEDS = 1200
ODD = 36
AGM = 8


def check(condition, why):
    if not condition:
        raise ValueError(why)


def up(n, d):
    return -((-n) // d)


@dataclass(frozen=True, slots=True)
class Box:
    """Raw integer endpoints in units of 1/S. Coerced ints are unscaled."""
    lo: int
    hi: int

    def __post_init__(self):
        check(type(self.lo) is int and type(self.hi) is int and self.lo <= self.hi,
              "invalid interval")

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, other):
        b = box(other)
        return Box(self.lo + b.lo, self.hi + b.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-box(other))

    def __rsub__(self, other):
        return box(other) + (-self)

    def __mul__(self, other):
        if type(other) is int:
            a, b = self.lo * other, self.hi * other
            return Box(min(a, b), max(a, b))
        b = box(other)
        ps = (self.lo*b.lo, self.hi*b.lo, self.lo*b.hi, self.hi*b.hi)
        return Box(min(ps) // S, up(max(ps), S))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if type(other) is int:
            check(other > 0, "positive divisor needed")
            return Box(self.lo // other, up(self.hi, other))
        b = box(other)
        check(b.lo > 0, "positive divisor needed")
        return self * Box(S*S // b.hi, up(S*S, b.lo))

    def __rtruediv__(self, other):
        return box(other) / self

    def sqrt(self):
        check(self.lo >= 0, "negative radicand")
        return Box(isqrt(self.lo*S), isqrt(self.hi*S-1)+1 if self.hi else 0)

    def inside(self, other):
        return other.lo <= self.lo <= self.hi <= other.hi

    def digits(self, places=33):
        check(S % (10**places) == 0, "unsupported display scale")
        factor = S // 10**places

        def show(v):
            x, y = divmod(abs(v), 10**places)
            return ("-" if v < 0 else "") + str(x) + "." + str(y).zfill(places)

        return [show(self.lo // factor), show(up(self.hi, factor))]


def box(n, denom=1):
    if isinstance(n, Box) and denom == 1:
        return n
    check(type(n) is int and type(denom) is int and denom > 0, "rational only")
    return Box(n*S // denom, up(n*S, denom))


def span(a, b):
    return Box(box(a).lo, box(b).hi)


H = box(318962660806235293262234807829, 10**30)
D = box(293577151524781422651863836599, 10**30)
R = box(1, 10**27)
K = span(box(9880, 100000), box(9881, 100000))
LOW = 888177960291499366085479
DEN = 10**24


def atanh(v):
    square = v*v
    check(square.hi < S, "series argument outside unit interval")
    power, total = v, box(0)
    for m in range(ODD):
        total += power / (2*m + 1)
        power *= square
    bound = up(max(abs(power.lo), abs(power.hi))*S, (2*ODD+1)*(S-square.hi))
    return total + Box(-bound, bound)


def log(x):
    check(x.lo > 0, "log on positive reals only")
    return 2*atanh((x-1)/(x+1))


@cache
def mu_point(h_raw):
    check(0 < h_raw < S, "h outside (0,1)")
    h = Box(h_raw, h_raw)
    hi, lo = box(1), h
    for _ in range(AGM):
        hi, lo = (hi+lo)/2, (hi*lo).sqrt()
    return h/span(lo, hi)


def mu(h):
    return span(mu_point(h.lo), mu_point(h.hi))


def moments(h):
    q = 1-h*h

    def seed(j):
        term = h if j == 1 else h*h*h
        ans = box(0)
        for m in range(SEEDS):
            ans += term
            term = term*q*((j+2*m)*(1+2*m))/(4*(m+1)**2)
        return ans + Box(0, (term/(h*h)).hi)

    ms = [box(1), seed(1), h, seed(3)]
    ell = mu(h)
    check(ms[1].lo <= ell.hi and ell.lo <= ms[1].hi, "independent M1 disagree")
    for j in range(2, N-1):
        ms.append(((j-1)*(1+h*h)*ms[j] - (j-2)*h*h*ms[j-2])/j)
    check(len(ms) == N+1 and all(0 < y.lo and y.hi < x.lo
                                 for x, y in zip(ms, ms[1:])), "moment order")
    return tuple(ms)


def powers_z(a, ms):
    signed = []
    power = box(1)
    for n, moment in enumerate(ms):
        signed.append(power*moment)
        power *= -a
        z = sum(comb(n, j)*v for j, v in enumerate(signed))/(1 << n)
        check(0 <= z.lo and z.hi*(1 << n) <= S, "power bound")
        yield z


def point(h, d, ms):
    a2 = 1-d*d
    delta = (1-a2*h*h).sqrt()
    powers = list(powers_z(a2.sqrt(), ms))
    check(len(powers) == N+1, "truncation mismatch")
    logs = sum(v/n for n, v in enumerate(powers) if n) + Box(0, up(S, (N+1) << N))
    geom = sum(powers) + Box(0, up(S, 1 << N))
    f = log(1+d) - 2*atanh(d*h/delta) - logs
    fd = 1/(1+d) - 2*h/delta - d/a2*(1-geom/2)
    return f, fd


def g(h, d):
    return mu(h)/(1-d*d).sqrt()-h-d/(1+d)


def derivative_lower(h, d):
    a = (1-d*d).sqrt()
    m = mu(h)
    return (m-h)/a - m*d*d/(a*a*a) - h*(1-h*h) + d/((1+d)*(1+d))


def on_path(h):
    d = K*(1-h*h).sqrt()/h
    check(0 < d.lo <= d.hi < S, "trial curve out of range")
    return d


def strip(mesh, require_all):
    """h measured in 1/1000 units. Adjacent closed cells share boundaries."""
    last, rows = 115, {}
    for name, start, stop, step in (("left", 115, 315, mesh),
                                    ("middle", 315, 325, 10),
                                    ("right", 325, 600, mesh)):
        failed = []
        worst, count = None, 0
        for i in range(start, stop, step):
            end = min(i+step, stop)
            check(last == i < end, "gap or inversion")
            last = end
            h = span(box(i, 1000), box(end, 1000))
            d = on_path(h)
            if name == "middle":
                margin = derivative_lower(h, d)
            else:
                margin = g(h, d) * (-1 if name == "left" else 1)
            if margin.lo <= 0:
                failed.append([i, end])
            if worst is None or margin.lo < worst[0]:
                worst = (margin.lo, i, end)
            count += 1
        check(last == stop and worst is not None, "missing segment")
        if require_all:
            check(not failed, (name, failed))
        rows[name] = {"cells": count, "unresolved": failed, "worst": list(worst[1:]),
                      "margin_floor_1e15": worst[0]*10**15//S}
    check(last == 600, "incomplete range")
    return rows


def bracket(f, low=LOW):
    left, right = (2*log(box(v, DEN)) for v in (low, low+1))
    margins = [f.lo-left.hi, right.lo-f.hi]
    check(min(margins) > 0, "strict value enclosure failed")
    return {"Q_open": [box(v, DEN).digits(24)[0] for v in (low, low+1)],
            "log_margins_floor_1e32": [v*10**32//S for v in margins]}


def local():
    hbox = span(H-R, H+R)
    dbox = span(D-16*R, D+16*R)
    check(hbox.inside(span(box(31, 100), box(33, 100))) and
          dbox.inside(span(box(29, 100), box(30, 100))), "local estimates inapplicable")
    check(315*S < hbox.lo*1000 and hbox.hi*1000 < 325*S, "outside middle")
    kbox = dbox*hbox/(1-hbox*hbox).sqrt()
    check(kbox.inside(K), "k escaped trial range")
    data = []
    for h in (H-R, H, H+R):
        f, fd = point(h, D, moments(h))
        data.append((f, fd, g(h, D)))
    check(data[0][1].lo > 0 > data[2][1].hi, "inner optimizer not located")
    check(data[0][2].hi < 0 < data[2][2].lo, "trial derivative not located")
    check(-R.lo < data[1][1].lo <= data[1][1].hi < R.lo, "center derivative")
    fstar = data[1][0] + span(-38*R, 38*R)
    return {"h": hbox.digits(), "d": dbox.digits(), "k": kbox.digits(),
            "lambda": ((1-dbox)/(1+dbox)).sqrt().digits(),
            "F0": data[1][0].digits(43), "F_star": fstar.digits(39),
            "Fd_at_d0": [row[1].digits(39) for row in data],
            "g_at_d0": [row[2].digits(39) for row in data], **bracket(fstar)}


def proof():
    check(885*100**2 > 1115*89**2 and 4*100**2 > 5*89**2, "tails")
    check(100*(LOW+1) < 89*DEN, "tail separation")
    return {"decimal_scale": 130, "AGM_steps": AGM, "atanh_terms": ODD,
            "seed_terms": SEEDS, "max_power": N, "local": local(),
            "h_unit": "0.001", "diagnostic_coarse": strip(5, False),
            "certificate": strip(1, True)}


def record(filename, data):
    path = Path(__file__).resolve().with_name(filename)
    out = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if sys.argv[1:] == ["--write"]:
        path.write_bytes(out)
    else:
        check(not sys.argv[1:], "expected no options or --write")
        check(path.read_bytes().replace(b"\r\n", b"\n") == out, "evidence mismatch")
    print(filename, "OK")


if __name__ == "__main__":
    result = proof()
    record("evidence.json", result)
    print("Strict Q interval", *result["local"]["Q_open"])
