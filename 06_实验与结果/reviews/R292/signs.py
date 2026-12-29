"""只核验 R284 单变量消元的符号计数。多项式按常数项到首项排列。"""

from collections import Counter
from fractions import Fraction as Q
from itertools import product


def poly(*values):
    c = list(map(Q, values))
    while c and not c[-1]:
        c.pop()
    return tuple(c)


ONE = poly(1)
ZERO = ()


def mul(a, b):
    c = [Q(0)] * (len(a) + len(b))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return poly(*c)


def div(a, b):
    assert b
    r = list(a)
    q = [Q(0)] * max(0, len(a) - len(b) + 1)
    while len(r) >= len(b):
        pos = len(r) - len(b)
        q[pos] = r[-1] / b[-1]
        for i, coeff in enumerate(b):
            r[pos + i] -= coeff * q[pos]
        while r and not r[-1]:
            r.pop()
    return poly(*q), tuple(r)


def quotient(a, b):
    q, r = div(a, b)
    assert not r
    return q


def gcd(a, b):
    while b:
        a, b = b, div(a, b)[1]
    return a


def deriv(a):
    return poly(*(i * v for i, v in enumerate(a) if i))


def radical(a):
    if len(a) <= 1:
        return a
    return quotient(a, gcd(a, deriv(a)))


def sign(x):
    return int(x > 0) - int(x < 0)


def tail(a, side):
    return sign(a[-1]) * side ** (len(a) - 1) if a else 0


def score(d, q):
    a = d
    b = div(mul(deriv(a), q), a)[1]
    if not b:
        return 0
    common = gcd(a, b)
    a, b = quotient(a, common), quotient(b, common)
    chain = [a, b]
    while True:
        r = div(a, b)[1]
        if not r:
            break
        a, b = b, tuple(-v for v in r)
        chain.append(b)
    assert len(chain[-1]) == 1

    def turns(side):
        v = [tail(f, side) for f in chain]
        return sum(s != t for s, t in zip(v, v[1:]))

    return turns(-1) - turns(1)


def count_patterns(d, polys):
    """反演每一坐标的 1、符号、符号平方三个矩。"""
    if len(d) <= 1:
        return Counter()
    moments = {}
    for powers in product(range(3), repeat=len(polys)):
        q = ONE
        for e, f in zip(powers, polys, strict=True):
            for _ in range(e):
                q = mul(q, f)
        moments[powers] = score(d, q)
    for i in range(len(polys)):
        updated = {}
        for prefix in product((-1, 0, 1), repeat=i):
            for suffix in product(range(3), repeat=len(polys) - i - 1):
                sums = [moments[prefix + (k,) + suffix] for k in range(3)]
                n, m, h = sums
                assert (h - m) % 2 == 0
                for s, value in ((-1, (h - m) // 2), (0, n - h), (1, (h + m) // 2)):
                    updated[prefix + (s,) + suffix] = value
        moments = updated
    assert min(moments.values()) >= 0
    return Counter({k: v for k, v in moments.items() if v})


def check(name, polys, roots):
    p = ONE
    for f in polys:
        if f:
            p = mul(p, f)
    p = radical(p)
    made = count_patterns(p, polys)
    interior = count_patterns(radical(deriv(p)), polys)
    patterns = set(made) | set(interior)
    patterns.update(tuple(tail(f, side) for f in polys) for side in (-1, 1))

    def direct(x):
        return tuple(sign(sum(a * x**i for i, a in enumerate(f))) for f in polys)

    roots = sorted(map(Q, set(roots)))
    known = Counter(direct(x) for x in roots)
    assert made == known, name
    if roots:
        samples = [roots[0] - 1, roots[-1] + 1]
        samples += [(a + b) / 2 for a, b in zip(roots, roots[1:])]
    else:
        samples = [Q(0)]
    assert patterns == set(known) | set(map(direct, samples)), name
    return {"case": name, "patterns": len(patterns), "roots": sum(made.values()),
            "derivative_distinct_roots": sum(interior.values())}


def audit_signs():
    left, right = poly(1, 1), poly(-1, 1)
    circle = poly(1, 0, 1)
    cases = [
        ("constant", [ZERO, poly(-3), poly(2)], []),
        ("linear", [poly(2, -3), ONE, ZERO], [Q(2, 3)]),
        ("no_real", [circle, poly(4, 0, 3)], []),
        ("multiple_derivative", [mul(left, left), mul(right, right), circle], [-1, 1]),
        ("shared", [mul(left, right), mul(right, right), mul(left, poly(0, -3))],
         [-1, 0, 1]),
        ("equal_nonadjacent_signs", [mul(left, right), poly(-4, 0, 1), ZERO], [-2, -1, 1, 2]),
    ]
    for a in (-1, 0, 1, 2):
        roots = ([Q(1, a)] if a else []) + ([1] if a != 1 else []) + ([-1] if a != -1 else [])
        cases.append((f"parameter_{a}", [poly(-1, a), mul(poly(a - 1), mul(right, right)),
                                         mul(poly(a + 1), left)], roots))
    result = [check(*case) for case in cases]
    assert result[3]["derivative_distinct_roots"] == 1
    return result
