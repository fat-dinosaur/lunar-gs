"""R319. All depths are synthetic, in units of r. Python 3.12 stdlib."""
import argparse
import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt
from pathlib import Path


SCALE = 10**10
UNIT = Q(1, SCALE)
XS = ((0, 100, 101, 201), (0, 9, 11, 20), (0, 7, 8, 9, 25))
ANGLES = (Q(1), Q(6, 5), Q(5, 4), Q(2))
VALUES = tuple(map(Q, ("1/16", "1", "2", "4", "16")))


def lower_sqrt(x):
    k = isqrt((x.numerator*SCALE**2)//x.denominator)
    return Q(k, SCALE)


def under(lam, theta):
    # Construct a rational target strictly below the conjectured sharp bound.
    c = 2-theta
    if c*c > lam*theta:
        return 4-(1-lam)*theta*c/(c-lam*theta)-UNIT
    return 2-(lower_sqrt(lam*lam+8*lam)+2*UNIT-lam)/2


def plane(xs, i, vi, j, vj):
    slope = (1/vj-1/vi)/(xs[j]-xs[i])
    u = tuple(1/vi+slope*(x-xs[i]) for x in xs)
    if min(u[0], u[-1]) <= 0:
        return None
    return tuple(1/v for v in u)


def certify(xs, truths, base, t, target):
    """Build a positive action. Square roots rounded down tighten the constraints."""
    lower, upper = [], []
    for u, v, old in zip(*truths, base, strict=True):
        lo, hi = min(u, v), max(u, v)
        left = hi-min(target, lower_sqrt((hi-old)**2+t*t))
        right = lo+min(target, lower_sqrt((lo-old)**2+t*t))
        assert right > 0 and right >= left
        lower.append(1/right)
        upper.append(1/left if left > 0 else None)

    # Intercept bounds are p >= lower_i - x_i*q and p <= upper_j - x_j*q.
    qlo, qhi = [], []
    for i, j in combinations(range(len(xs)), 2):
        dx = xs[j]-xs[i]
        if upper[i] is not None:
            qlo.append((lower[j]-upper[i])/dx)
        if upper[j] is not None:
            qhi.append((upper[j]-lower[i])/dx)
    q = max(qlo) if qlo else min(qhi, default=Q(0))
    assert not qhi or q <= min(qhi)
    p = max(v-x*q for x, v in zip(xs, lower, strict=True))
    for x, u, v, old in zip(xs, *truths, base, strict=True):
        assert p+q*x > 0
        w = 1/(p+q*x)
        for z in (u, v):
            assert abs(w-z) <= target and (w-z)**2 <= (old-z)**2+t*t
    return upper.count(None)


def run_support(xs):
    n = len(xs)-1
    lam = Q(min(xs[1]-xs[0], xs[-1]-xs[-2]), xs[-1]-xs[0])
    targets = {a: under(lam, a) for a in ANGLES}
    rows = [plane(xs, 0, u, n, v) for u, v in product(VALUES, repeat=2)]
    internal = rejected = total = unbounded = 0
    for u, v in combinations(rows, 2):
        widths = [abs(a-b) for a, b in zip(u, v, strict=True)]
        diameter = max(widths)
        internal += diameter > max(widths[0], widths[-1])
        truths = tuple(tuple(z*2/diameter for z in row) for row in (u, v))
        candidates = set()
        for i, j in combinations(range(n+1), 2):
            for f, g in product(truths, repeat=2):
                base = plane(xs, i, f[i], j, g[j])
                if base is None:
                    rejected += 1
                else:
                    candidates.add(base)
        for base in candidates:
            for t, target in targets.items():
                unbounded += certify(xs, truths, base, t, target)
                total += 1
    return dict(addresses=xs, lam=str(lam), truth_pairs=len(rows)*(len(rows)-1)//2,
                strictly_interior_max=internal, rejected_before_dedup=rejected,
                pairs_with_base=total//len(ANGLES), verified=total,
                nonpositive_depth_lower=unbounded)


def sharpness(xs, theta):
    # B is the first address, C the last. Reverse when left gap is smaller.
    if xs[1]-xs[0] < xs[-1]-xs[-2]:
        xs = tuple(-x for x in reversed(xs))
    n = len(xs)-1
    lam = Q(xs[n]-xs[n-1], xs[n]-xs[0])
    eps = Q(1, 2**48)
    row = plane(xs, 0, eps, n, Q(4))
    v = row[n-1]
    old = plane(xs, 0, Q(2), n-1, v)
    assert old and max(abs(z-2) for z in row) == 2
    assert old[0] == 2 and old[n-1] == v
    t = under(lam, theta)
    s = min(t, theta)
    assert s < 2 and 1/(lam/(2-s)+(1-lam)/(4-t)) > v+s


def edge_checks():
    # A positive solution for a triple can have zero inverse depth at a fourth address.
    xs = (0, 1, 2, 100)
    for x in xs[:3]:
        w = Q(300, 100-x)
        for d in (Q(2), Q(4)):
            assert abs(w-d) < 3 and (w-d)**2 <= (3-d)**2+1
    assert plane(xs, 0, Q(3), 2, Q(300, 98)) is None
    assert certify(xs, ((Q(2),)*4, (Q(4),)*4), (Q(3),)*4, Q(1), Q(1)) == 0
    # Exact crossover between the sloping cutoff and the harmonic intersection.
    branches = {"low": 0, "equal": 0, "high": 0}
    for lam in (Q(1, 10), Q(1, 4), Q(1, 3), Q(3, 8)):
        z = lam/(1-lam)
        for b in (z*z/2, z*z, (z*z+lam)/2):
            assert 0 < b < lam
            k = 1+b/z
            if b <= z*z:
                branches["equal" if b == z*z else "low"] += 1
                assert b <= (lam*k)**2
                continue
            branches["high"] += 1
            m = 2*z*(1+z)/(b-z*z)
            p, q = k*m, lam*k*m
            assert m > 2 and q == z*(m+2) and p == m+q+2
            assert q*(q+2) == b*m*(m+2) and q > b*m
            assert (1-b)/p+b/q == 1/m and (1-b)/p+b/(q+2) == 1/(m+2)
            # First branch, varying sign of c; theta=1 includes u=d and e=0.
            for theta in (Q(1), Q(6, 5), Q(5, 4)):
                d = 2-theta
                assert d*d > lam*theta
                c = (1-lam)*theta*d/(d-lam*theta)-2
                u, e = theta, 2+c-d
                assert lam*u*e == z*(2+c)*(u-d)
                j0 = b*u*e-d*(2+c-u)
                j = -(q+d)**2+(u-e)*(q+d)+b*(m+u)*(m+e)
                assert j == j0+(u-c-d)*q+b*(u+c-d)*m > 0
    return branches


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    args = ap.parse_args()
    branches = edge_checks()
    targets = list(product(XS+((0, 1, 2), (0, 1, 3)), ANGLES+(Q(4, 3),)))
    for xs, t in targets:
        sharpness(xs, t)
    rows = [run_support(xs) for xs in XS]
    report = dict(theta=list(map(str, ANGLES)), depths=list(map(str, VALUES)),
                  sqrt_grid=str(UNIT), supports=rows, verified=sum(r["verified"] for r in rows),
                  near_sharp_rejections=len(targets), cutoff_branches=branches)
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    path = Path(__file__).with_name("checks.json")
    if args.create:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    assert path.read_text(encoding="utf-8") == text
    print(text)


if __name__ == "__main__":
    main()
