"""Independent R139 verifier. No floating point, search code or project imports."""
import json
import sys
from functools import lru_cache
from fractions import Fraction as Q
from math import comb, factorial, prod
from pathlib import Path

S = 10**15              # denominator of b and u
D = 10**12              # denominator of claimed endpoints
A = 10**24              # integer Chebyshev coefficient scale
CASES = [(4, k) for k in range(3)] + [(7, k) for k in range(4)] + [
    (64, k) for k in (0, 1, 2, 3, 4, 32)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cheb(a, b, n, second=False):
    """b**n times T_n(a/b) or U_n(a/b)."""
    x, y = 1, (2 if second else 1)*a
    for _ in range(n):
        x, y = y, (2*a)*y - (b*b)*x
    return x


def roots(n):
    # All positive roots, largest first. The mesh only discovers brackets.
    def evaluate(a, b):
        return cheb(a, b, n - n % 2, second=bool(n % 2))

    base = n*n
    result = []
    last = evaluate(base, base)
    for j in reversed(range(base)):
        v = evaluate(j, base)
        require(v != 0, "root on initial mesh")
        if last*v < 0:
            l, r, d = j, j+1, base
            for _ in range(110):
                m = l+r
                l, r, d = 2*l, 2*r, 2*d
                mid = evaluate(m, d)
                require(mid != 0, "root on bisection mesh")
                if v*mid > 0:
                    l = m
                else:
                    r = m
            require(0 < l < r < d and evaluate(l, d)*evaluate(r, d) < 0, "root signs")
            if result:
                require(Q(r, d) < result[-1][0], "root overlap")
            result.append((Q(l, d), Q(r, d)))
        last = v
    require(len(result) == n//2, "missing root")
    return result


@lru_cache(None)
def reference(n):
    """h/A coefficients of H approximation. e/A uniform residual bound."""
    h = [0]*n
    e = 0
    if n % 2:
        h[0], remainder = divmod(A, n)
        e += int(remainder != 0)
    for r, (l, u) in zip(range(1+n%2, n, 2), roots(n), strict=True):
        lo, hi = Q(2*A)/(n*u), Q(2*A)/(n*l)
        h[r] = lo // 1
        e += -(-hi // 1) - h[r]
    require(0 <= e <= 2*n, "wide coefficient bracket")
    return tuple(h), e


def powers(n, h, b):
    """Integer coefficients of A times the corrected rational surrogate."""
    c = list(h) + [0]*(2*len(b))
    require(A % (2*S) == 0, "coefficient scale")
    for j, bj in enumerate(b):
        r = 2*j+1
        c[n-r] -= bj*(A//(2*S))
        c[n+r] -= bj*(A//(2*S))
    # T_{j+1} = 2 u T_j - T_{j-1}
    p, prev, t = [0]*len(c), [0, 1], [1]  # T_{-1} = T_1
    for cj in c:
        for i, a in enumerate(t):
            p[i] += cj*a
        nxt = [0] + [2*a for a in t]
        for i, a in enumerate(prev):
            nxt[i] -= a
        prev, t = t, nxt
    return p


def bernstein(p):
    d = len(p)-1
    den = factorial(d)
    scaled = [a*(den//comb(d, j)) for j, a in enumerate(p)]
    control = [sum(comb(i, j)*scaled[j] for j in range(i+1)) for i in range(d+1)]
    return control, den


def split(v):
    """de Casteljau at 1/2. Both children take a factor 2**degree in denominator."""
    d = len(v)-1
    left, right = [v[0] << d], [v[-1] << d]
    for shift in reversed(range(d)):
        v = [a+b for a, b in zip(v, v[1:])]
        left.append(v[0] << shift)
        right.append(v[-1] << shift)
    return left, right[::-1]


def cover(p, e, upper):
    """Cover [0,1] by certified closed leaves. Refuse unresolved leaves."""
    limit = A*upper - D*e
    d = len(p)-1
    control, den = bernstein(p)
    stack = [(control, den, 0)]
    leaves = depth = 0
    while stack:
        v, den, level = stack.pop()
        bound = limit*den
        if D*max(map(abs, v)) <= bound:
            leaves += 1
            depth = max(depth, level)
            require(leaves <= 20000, "leaf budget")
            continue
        require(D*max(abs(v[0]), abs(v[-1])) <= bound, "primal endpoint")
        require(level < 64, "unresolved interval")
        left, right = split(v)
        stack.extend([(right, den << d, level+1), (left, den << d, level+1)])
    return leaves, depth


def check_weights(xs, ws, weights):
    require(sum(map(abs, weights)) == 1, "dual norm")
    for j in range(len(xs)-1):
        require(sum(z*w*x**(2*j) for x, w, z in zip(xs, ws, weights, strict=True)) == 0,
                "dual moment")


def dual(n, h, e, points):
    require(all(0 <= x <= S for x in points) and points == sorted(set(points)), "dual points")
    xs = [Q(x, S) for x in points]
    ws = [x*Q(cheb(a, S, n), S**n) for x, a in zip(xs, points, strict=True)]
    require(all(ws), "zero weight function")
    lam = [Q(1)/(w*prod(x*x-y*y for y in xs if x != y)) for x, w in zip(xs, ws, strict=True)]
    norm = sum(map(abs, lam))
    weights = [v/norm for v in lam]
    check_weights(xs, ws, weights)

    def ref_at(a):
        return sum(Q(c*cheb(a, S, r), S**r) for r, c in enumerate(h) if c)

    raw = abs(sum(z*ref_at(a) for z, a in zip(weights, points, strict=True)))
    return max(Q(1), (raw-e)/A)


def saturation(n, k, m):
    """Finite bookkeeping for the normalized squared geometric sum."""
    require(m == 2*n, "kernel length")
    samples = [(-1)**(j+j//n) for j in range(m)]
    eps = (-1)**(n+1)
    require(samples[n:] == [eps*v for v in samples[:n]], "signed period")
    # In |sum exp(irt)|^2, frequency r occurs m-|r| times.
    modes = range(1-m, m)
    require(sum(m*(m-abs(r)) for r in modes if r % m == 0) == m*m, "kernel partition")
    degree = max(abs(r) for r in modes if (-1)**abs(r) == eps)
    require(degree == n+2*k-1, "saturation degree")


def verify(row):
    require(type(row) is dict, "record type")
    for name in ("N", "k", "lower", "upper"):
        require(type(row.get(name)) is int, "integer field")
    n, k, lo, hi = (row[name] for name in ("N", "k", "lower", "upper"))
    require((n, k) in CASES, "unknown case")
    require(D <= lo <= hi <= 10*D and (hi-lo)*10**6 <= D, "interval")
    keys = {"N", "k", "lower", "upper"}
    if k == n//2:
        require(set(row) == keys | {"kernel"} and type(row["kernel"]) is int, "kernel record")
        saturation(n, k, row["kernel"])
        require(lo == hi == D, "kernel interval")
        return 0, 0
    require(set(row) == keys | {"b", "u"}, "record fields")
    for name, length in (("b", k), ("u", k+1)):
        require(type(row[name]) is list and len(row[name]) == length and
                all(type(x) is int and abs(x) <= 100*S for x in row[name]), "witness array")
    h, e = reference(n)
    require(dual(n, h, e, row["u"]) >= Q(lo, D), "dual lower")
    return cover(powers(n, h, row["b"]), e, hi)


def decimal(ticks):
    return f"{ticks//D}.{ticks%D:012d}"


def audit(rows):
    require(type(rows) is list and len(rows) == len(CASES), "case count")
    lines = []
    for (n, k), row in zip(CASES, rows, strict=True):
        leaves, depth = verify(row)
        require((row["N"], row["k"]) == (n, k), "case order")
        lo, hi = row["lower"], row["upper"]
        if k != 0:
            require(hi < previous, "no certified gap")
        previous = lo
        old = "-"
        if k == 1:
            h, e = reference(n)
            # C_N - c_N = H_N(0) - (last cosine coefficient)/2.
            old_floor = (2*sum(h)-h[-1]-2*e)*D//(2*A)
            require(old_floor > hi, "printed expression not separated")
            old = decimal(old_floor)
        lines.append(f"{n} {k} {decimal(lo)} {decimal(hi)} {hi-lo} {leaves} {depth} {old}")
    return lines


def distinct(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate key")
    return dict(pairs)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=distinct)


if __name__ == "__main__":
    require(len(sys.argv) <= 2, "usage: verify.py [candidates.json]")
    path = sys.argv[1] if len(sys.argv) == 2 else Path(__file__).with_name("candidates.json")
    report = audit(load(path))
    print("N k lower upper width_e-12 leaves depth old_floor")
    print("\n".join(report))
