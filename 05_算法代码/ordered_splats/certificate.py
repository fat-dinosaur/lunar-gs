"""Exact rational enclosure for the registered central-pixel branch, not for GPU arithmetic."""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import argparse
import json


class Bounds:
    """Closed intervals. No floating-point arithmetic inside a bound."""
    def __init__(self, lo, hi=None):
        self.lo = F(lo)
        self.hi = F(hi) if hi is not None else self.lo

    def __neg__(self):
        return Bounds(-self.hi, -self.lo)

    def __add__(self, other):
        b = bound(other)
        return Bounds(self.lo+b.lo, self.hi+b.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self+(-bound(other))

    def __rsub__(self, other):
        return bound(other)+(-self)

    def __mul__(self, other):
        b = bound(other)
        corners = [x*y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Bounds(min(corners), max(corners))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = bound(other)
        if b.lo <= 0 <= b.hi:
            raise ArithmeticError("denominator")
        return self*Bounds(1/b.hi, 1/b.lo)

    def __rtruediv__(self, other):
        return bound(other)/self


def bound(value):
    return value if isinstance(value, Bounds) else Bounds(value)


def need(ok, why):
    if not ok:
        raise ArithmeticError(why)


def cutoff():
    # exp(q) vs 255*.18, using a geometric upper bound on the series tail.
    def series(x):
        terms = [x**k/factorial(k) for k in range(26)]
        return sum(terms), sum(terms)+terms[-1]*x/26/(1-x/27)
    target = F("45.9")
    need(series(F("3.82"))[1] < target < series(F("3.83"))[0], "exp gate")


def radius(mid, det):
    disc = mid*mid-det
    low, high = max(F(".1"), disc.lo), max(F(".1"), disc.hi)
    for k in range(1, 20):
        left = F((k-1)**2, 9)-mid.lo
        right = F(k*k, 9)-mid.hi
        if (left < 0 or left*left < low) and right > 0 and right*right > high:
            return k
    raise ArithmeticError("radius")


def tile(p, r):
    def endpoint(x):
        return min(5, max(0, int((x-r)/16))), min(5, max(0, int((x+r+15)/16)))
    a, b = endpoint(p.lo), endpoint(p.hi)
    need(a == b, "tile")
    return a


def check_node(idx, delta):
    x = F(idx % 41 - 20, 2)+F(".17")
    y = F(1 if idx < 41 else -1, 2)
    z = F(".37")+delta if idx < 41 else Bounds(0)
    u, v, f = F(".8"), F(".6"), F("46.875")
    X = u*x+v*z
    D = F("37.5")+v*x-u*z
    need(D.lo > F(".2"), "near")
    a, b = X/D, y/D
    limit = F("1.3")*F("32.5")/f
    need(all(-limit < t.lo <= t.hi < limit for t in (a, b)), "FOV clamp")
    # Entries of J diag(sigma); no renderer calls.
    g = f/D
    xx = g*(u-v*a)*F("1.15")
    xz = g*(v+u*a)*F(".15")
    yx = -g*v*b*F("1.15")
    yy = g*F(".95")
    yz = g*u*b*F(".15")
    m = xx*xx+xz*xz+F(".3")
    n = yx*yx+yy*yy+yz*yz+F(".3")
    cross = xx*yx+xz*yz
    det = m*n-cross*cross
    need(det.lo > 0, "det")
    ux, vy = f*X/(D+F("1e-7")), f*y/(D+F("1e-7"))
    r = radius((m+n)/2, det)
    limits = (tile(32+ux, r), tile(32+vy, r))
    present = all(lo <= 2 < hi for lo, hi in limits)
    half = (n*ux*ux-2*cross*ux*vy+m*vy*vy)/(2*det)
    need(half.lo > 0 and (half.hi < F("3.82") or half.lo > F("3.83")), "alpha")
    return (idx, r, limits, present, present and half.hi < F("3.82")), D


def branch(delta):
    rows = [check_node(i, delta) for i in range(82)]
    rows.sort(key=lambda item: item[1].lo)
    for (_, front), (_, back) in zip(rows, rows[1:]):
        need(front.hi < back.lo, "strict order")
    return [item[0] for item in rows]


def proof():
    cutoff()
    # Try progressively finer exact covers; all leaves must have the same trace.
    for depth in range(10):
        n = 2**depth
        grid = [F(2*i-n, 250*n) for i in range(n+1)]
        try:
            traces = [branch(Bounds(a, b)) for a, b in zip(grid, grid[1:])]
        except ArithmeticError:
            continue
        need(all(x == traces[0] for x in traces), "branch changes in the interval")
        rows = traces[0]
        active = [x[0] for x in rows if x[-1]]
        t = F(".82")**len(active)
        need(t > F(".0001"), "transmission lower bound")
        return dict(interval=["-1/250", "1/250"], subdivisions=n,
                    tile_count=sum(x[-2] for x in rows), active=active,
                    T_lower=str(t), radius_by_id=[x[1] for x in sorted(rows)])
    raise ArithmeticError("inconclusive interval certificate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).with_suffix(".json")
    summary = proof()
    cpu = json.loads(output.with_name("cpu.json").read_bytes())
    need(summary["active"] == cpu["double"]["controls"]["baseline"]["active"], "CPU match")
    if args.record:
        output.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8", newline="\n")
    else:
        need(summary == json.loads(output.read_bytes()), "replay")
    print("OK", summary["subdivisions"], "intervals", len(summary["active"]), "contributors")
