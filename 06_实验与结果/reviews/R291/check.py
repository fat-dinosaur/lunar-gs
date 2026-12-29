"""R291. Exact polynomial identities, endpoint witnesses and certified bounds."""

import argparse
import json
from fractions import Fraction as F
from itertools import product
from math import isqrt
from pathlib import Path

ONE = F(1)
SIGN = (1, -1, -1, 1)


def interpolate(values):
    """From samples at 0,1,... by Newton forward differences, ascending powers."""
    a = [F(0)] * len(values)
    basis = [ONE]
    while values:
        for k, c in enumerate(basis):
            a[k] += c * values[0]
        values = [b - a0 for a0, b in zip(values, values[1:])]
        n = len(basis)
        basis = [(hi - (n - 1) * lo) / n for hi, lo in zip([0] + basis, basis + [0])]
    return a


def coefficients(fun, size):
    tab = {idx: fun(*idx) for idx in product(*map(range, size))}
    for i, n in enumerate(size):
        for idx in product(*(range(1 if k == i else m) for k, m in enumerate(size))):
            keys = [idx[:i] + (j,) + idx[i + 1:] for j in range(n)]
            tab.update(zip(keys, interpolate([tab[t] for t in keys])))
    assert all(c.denominator == 1 for c in tab.values())
    return {key: int(c) for key, c in tab.items()}


def original_raw(r, c, l):
    # R283, TRANSITION: L times P. Multidegrees bounded by (3,4,4).
    e = 2 + 3 * c
    x, y = 2 * r, 6 + 4 * r
    h = 3 * (1 + r) * e * (1 + l)
    a, b = h + (4 + 3 * c) * y * l, h - c * y * l
    m, n = h - (2 + c) * x * l, e * (1 + l) + (2 + c) * l
    return ((23 * e + 9 * n) * a * b * m
            - e * n * ((7 * b + 9 * a) * y * m + 16 * x * a * b))


def alternative_raw(j, d, z):
    # R291, INDEPENDENT: P. Multidegrees bounded by (3,3,4).
    t = 2 + 2 * d
    h = (3 + j) * (t * (1 + z) + d)
    l, m = h - 2 * (t - d), h - 2 * (j + 2) * d
    n = h + 2 * (j + 2) * (2 * t - d)
    return ((32 * z + 18) * l * m * n
            - z * (z + 2) * t * (32 * m * n + (j + 2) * (18 * l * n + 14 * l * m)))


def identities():
    old = coefficients(original_raw, (4, 5, 5))
    new = coefficients(alternative_raw, (4, 4, 5))
    assert all(v == 0 for (_, _, k), v in old.items() if k == 0)
    assert all(v == 0 for (_, _, k), v in new.items() if k == 4)
    # 96 (3L - 1)^2 (11L + 17) and the cubic with positive quadratic part.
    assert [old[3, 0, k] for k in range(1, 5)] == [96 * x for x in (17, -91, 87, 99)]
    assert [old[3, 1, k] for k in range(1, 5)] == [80 * x for x in (141, -283, 867, 747)]
    assert 283**2 < 4 * 141 * 867
    # 48 (z - 3)^2 (17z + 11) and the cubic with positive z-weighted quadratic.
    assert [new[0, 0, k] for k in range(4)] == [48 * x for x in (99, 87, -91, 17)]
    assert [new[0, 1, k] for k in range(4)] == [8 * x for x in (3141, 3552, -323, 450)]
    assert 323**2 < 4 * 3552 * 450
    old_rest = [v for (i, j, k), v in old.items() if k and (i < 3 or j > 1)]
    new_rest = [v for (i, j, k), v in new.items() if k < 4 and (i or j > 1)]
    assert min(old_rest) > 0 and min(new_rest) > 0
    return {"R283": [len(old_rest), min(old_rest)], "R291": [len(new_rest), min(new_rest)]}


def plane(z):
    return sum(s / x for x, s in zip(z, SIGN)) == 0 and min(z) > 0


def worlds(low):
    # All four intervals have width 2. Fix one endpoint, then allocate slack.
    first = [1 / (a if s > 0 else a + 2) for a, s in zip(low, SIGN)]
    diff = sum(s * q for s, q in zip(SIGN, first))
    widths = [2 / (a * (a + 2)) for a in low]
    for j, edge in product(range(4), range(2)):
        use = [F(0)] * 4
        use[j] = edge * widths[j]
        left = diff - use[j]
        for i in range(4):
            if i != j:
                use[i] = min(widths[i], left)
                left -= use[i]
        assert left == 0 and min(use) >= 0
        row = [1 / (q - s * u) for q, s, u in zip(first, SIGN, use)]
        assert plane(row) and all(a <= x <= a + 2 for a, x in zip(low, row))
        assert row[j] == low[j] + (2 * edge if SIGN[j] > 0 else 2 - 2 * edge)
        yield row


def sqrt_bounds(q):
    scale = 10**18
    lo = F(isqrt(int(q * scale**2)), scale)
    hi = lo if lo**2 == q else lo + ONE / scale
    assert lo**2 <= q <= hi**2
    return lo, hi


def scene(t, a, b=None, mirror=False):
    if mirror:
        b = 2 / (6 / (a + 4) + 1 / (a + 2))
        base = [a + 2, b, b, (a + 4) / 6]
        low = [a, a, a, a + 2]
        edges = [a + 2, a, a]
    else:
        b = b if b is not None else a + 2
        c = 1 / (1 / a + 1 / (6 * a) - 1 / b)
        base = [a, b, c, 6 * a]
        low = [a, a, a + 2, a]
        edges = [a, a + 2, a + 4]
    rows = list(worlds(low))
    assert plane(base) and len(rows) == 8
    assert max(base + [a0 + 2 for a0 in low]) == 6 * min(base + low)
    # Every midpoint is protected and the diameter forces r >= 1.
    assert t > 1 and all(abs(a0 + 1 - q) <= 1 for row in rows for a0, q in zip(low, row))
    roots = [sqrt_bounds((x - z)**2 + t**2) for x, z in zip(base, edges)]

    def active(p):
        # The upper root endpoints relax all three protection conditions.
        h = -1 if mirror else 1
        action = [z + h * s * step for z, s, step in zip(edges, SIGN, p)]
        q = 1 / action[1] + 1 / action[2] - 1 / action[0]
        assert min(action) > 0 and q > 0
        action.append(1 / q)
        lower = a + 4 - action[3] if mirror else action[3] - a
        return lower, action

    lower, _ = active([u for _, u in roots])
    upper, answer = active([l for l, _ in roots])
    assert plane(answer) and lower <= upper
    err = max(abs(y - z) for row in rows for y, z in zip(answer, row))
    assert err == upper and upper - lower < F(1, 10**15)
    for row in rows:
        assert all((y - z)**2 <= (x - z)**2 + t**2 for x, y, z in zip(base, answer, row))
    return lower, upper


def cases():
    values = {}

    def record(key, t, a, **kwargs):
        low, high = scene(t, a, **kwargs)
        values[key] = [str(low), str(high)]
        return low, high

    for t in [F("1.329"), F("1.3293")]:
        old = record(f"a4_{t}", t, F(4))
        new = record(f"a4.03_{t}", t, F("4.03"))
        assert old[1] < 3 - t < new[0]
    t = F("1.3293")
    assert old[1] - (3 - t) == -F(10827669757, 14642442265000)
    a, c = F("4.03"), F(243009, 30050)
    assert c == 1 / (1 / a + 1 / (6 * a) - 1 / (a + 2))
    p = F("1.3306")
    assert p**2 > t**2 + (c - a - 4)**2
    gap = 1 / (1 / (a + 2 - t) + 1 / (a + 4 - p) - 1 / (a + t)) - a - (3 - t)
    assert gap == F(6941164649, 29604686350000) < new[0] - (3 - t)
    t = F(5, 4)
    assert record("R271", t, F(4)) == (F(1175, 604),) * 2
    assert record("R283_mirror", t, F(31, 20), mirror=True)[0] > F("1.963") > F(1175, 604)
    t, a, b = F("1.3301"), F("4.08"), F("6.13")
    c = 1 / (1 / a + 1 / (6 * a) - 1 / b)
    assert c == F(375156, 46075)
    p, q = F("1.331040"), F("1.331558")
    assert p**2 > t**2 + (b - a - 2)**2 and q**2 > t**2 + (c - a - 4)**2
    gap = 1 / (1 / (a + 2 - p) + 1 / (a + 4 - q) - 1 / (a + t)) - a - (3 - t)
    assert gap == F(38089553861, 1507700671994000) > 0
    assert record("R291", t, a, b=b)[0] > 3 - t + gap
    return values


def bracket():
    # Original upper endpoint: outward h, lower sqrt(J).
    t, h = F("1.46"), F("0.5")
    d, delta = 2 - t, 2 * t - 2
    w, u = 2 * delta**2 / (3 - 2 * t) - 2 - 3 * d, 3 * d
    assert w == F(877, 50) and w > 2 * d > h and h**2 > 9 - 6 * t
    E = 3 * (u + h) * (w + u) / (w * (w - h))
    J = (t - 1) / d - t / (d * (w / 2 + t))
    assert E < F("0.41") and J > F("0.76")**2
    assert 6 * (F("0.76") - E) > 1 + E

    t, h = F("1.38"), F("0.85")
    d, delta, B, e = 2 - t, 2 * t - 2, 3 - t, 3 - 2 * t
    assert B + h > 3 * d and 3 * e < h**2 and 2 * d < t and 1 / B < 1 / d - 1 / t
    w1, w2 = F("4.90"), F("6.59")
    assert min(2 * delta**2 / e + t - 2 * d, 8 * d**2 / e - 2 - 3 * d) > w1
    for w in (0, w2):
        assert e * (w**2 + 2 * t * w + 4 - 3 * d**2) < 4 * delta * d * (w + 1 + d)
    for a, b in [("0", "0.55"), ("0.55", "0.60")]:
        n = (1 + F(a)) * (w1 + 2 - B) / 2
        assert (t - 1) / (d * (1 + 2 / n + d * (2 * t - 1) / n**2)) > F(b)**2
    Z = lambda w: (w + B) / F("0.60") + B + h
    assert 2 * Z(w1) / (w1 - h) - 1 < 6
    assert Z(w1) / (F("0.8") * (w1 + 2 - B) - d) < 6
    w = w2
    assert 2 * Z(w) / w < 6
    assert w / (w + 2) > F("0.767") and (w + 2) / (w + 4) > F("0.811")
    assert (w - h) / w > F("0.811")
    assert (w * h)**2 * (2 / (w + 2)**4 + 1 / (w * (w - h))**2) < F("0.183")**2
    diff = w / F("0.622") - F("2.5") + d
    assert diff > 0 and diff**2 > F("0.25") + (w + d) * (w + t) / delta
    assert 2 * F("0.767") - 1 - F("0.183") == F("0.351") > F(2, 6)
    assert F("0.767") + F("0.622") - 1 - F("0.183") == F("0.206")
    assert F("0.811") * F("0.206") > F(1, 6)
    return ["1.3301", "1.38"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    result = dict(coefficients=identities(), radii=cases(), strict_bracket_K6=bracket())
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if parser.parse_args().verify:
        assert Path(__file__).with_name("checks.json").read_text(encoding="utf-8") == content
    print(content, end="")
