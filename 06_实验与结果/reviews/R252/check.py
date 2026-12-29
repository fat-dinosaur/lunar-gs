"""Exact checks for R252. Standard library only. No external inputs."""
import argparse
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path

BUDGETS = tuple(F(i, 8) for i in range(17))


def check(condition, *details):
    if not condition:
        raise AssertionError(details)


def margins(worlds):
    return [(min(col), max(col)) for col in zip(*worlds, strict=True)]


def check_readings(worlds, shared, theta, radius):
    """Check both actions directly. Infer r>=1 via diameter or tight protection."""
    lower = False
    worst = F(0)
    for (lo, hi), a in zip(margins(worlds), shared, strict=True):
        check(hi - lo <= 2, lo, hi)
        # Closest point to zero with error <= 1. Every protection interval contains zero.
        independent = min(lo + 1, max(F(0), hi - 1))
        for action, bound in ((independent, 1), (a, radius)):
            for d in (lo, hi):
                sq = (action - d) ** 2
                check(sq <= d * d + theta * theta and sq <= bound * bound,
                      "endpoint", lo, hi, theta, action, d, bound)
        worst = max(worst, abs(a - lo), abs(a - hi))
        lower |= (hi - lo == 2)
        for l, h in ((lo, hi), (-hi, -lo)):
            # h-1 is the upper endpoint of the protection interval imposed by l.
            lower |= (h - 1 >= l and (h - 1 - l) ** 2 == l * l + theta * theta)
    check(lower and worst == radius, "r, R", lower, worst, radius)


def circuit_bound(weights, theta):
    w, m, k = sum(weights), min(weights), max(weights)
    if theta <= 1:
        return max(1, min(F(w, m) - 1, 1 + F(w - (1 + theta) * k, m)))
    return max(1, F(2 * (w - k), w), F(2 * (w - k) - theta * (w - m), m))


def single():
    count = tight_first = 0
    for size in (3, 4, 5):
        for raw in product((1, F(3, 2), 2, F(7, 2)), repeat=size - 1):
            b = tuple(map(F, raw))
            t, d = sum(b), max(b)
            q = t - d
            weights = (F(1), *b)

            def total(values):
                return sum(v * w for v, w in zip(values, b, strict=True))

            for theta in BUDGETS:
                if theta <= 1:
                    s = 1 + theta
                    high = q * s + min(2, d * s)
                    other = [[0 if j == i else q * s / (t - b[i])
                              for j in range(len(b))] for i in range(len(b))]
                    other.append([high / t] * len(b))
                    worlds = [(total(v), *v) for v in other]
                else:
                    p = 2 * (t + 1 - d)
                    worlds = []
                    for j, weight in enumerate(weights):
                        delta = p / (1 + t - weight)
                        v = [0 if i == j else delta for i in range(1, size)]
                        worlds.append((p if j == 0 else p - delta, *v))
                bounds = margins(worlds)
                check(all(row[0] == total(row[1:]) for row in worlds))
                check(all(l == 0 for l, _ in bounds[1:]))
                high = bounds[0][1]
                # All non-targets can vanish, and their errors also cost at most R.
                radius = max(1, high - t * theta, high / (1 + t))
                check(radius == circuit_bound(weights, theta), weights, theta, radius)
                lower = [max(0, h - radius) for _, h in bounds[1:]]
                upper = [min(theta, l + radius) for l, _ in bounds[1:]]
                x = max(total(lower), high - radius)
                span = total(upper) - total(lower)
                frac = (x - total(lower)) / span if span else 0
                sub = [l + frac * (h - l) for l, h in zip(lower, upper, strict=True)]
                check(total(sub) == x and 0 <= frac <= 1)
                check_readings(worlds, (x, *sub), theta, radius)
                count += 1
                tight_first += int(theta == 0 and d >= 2)
    return {"ordered_weights": count // len(BUDGETS), "cases": count,
            "D_at_least_2": tight_first}


def line():
    xs = tuple(map(F, (-5, -3, -1, 0, F(1, 2), 2, 4, 7)))
    sets = triples = count = 0
    for size in range(3, len(xs) + 1):
        for xx in combinations(xs, size):
            sets += 1
            directed = [(x, y, z) for a, b, c in combinations(xx, 3)
                        for x, y, z in ((a, b, c), (c, b, a))]
            m = max((z - x) / (y - x) for x, y, z in directed)
            for x, y, z in directed:
                if (z - x) / (y - x) != m:
                    continue
                triples += 1
                ts = [(v - x) / (y - x) for v in xx]
                check(all(1 - m <= t <= 0 or 1 <= t <= m for t in ts))
                for theta in BUDGETS:
                    if theta <= 1:
                        s, c = 1 + theta, (1 - theta) / (m - 1)
                        worlds = [[s * (t - 1) for t in ts], [s * t for t in ts],
                                  [s * t + c * (t - 1) for t in ts]]
                        actions = [theta * (2 * t - 1) for t in ts]
                        check(all(any(row[ts.index(t)] == 0 for row in worlds)
                                  for t in (0, 1)))
                        lower = max(row[ts.index(m)] for row in worlds) - (2 * m - 1) * theta
                    else:
                        worlds = [[F(a)] * size for a in (1, -1)]
                        actions, lower = [F(0)] * size, F(1)
                    check(lower == 1 + m * max(0, 1 - theta))
                    check_readings(worlds, actions, theta, lower)
                    count += 1
    return {"sets": sets, "maximizing_directed_triples": triples, "cases": count}


def det(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])


def circuits(points):
    for ids in combinations(range(len(points)), 3):
        tri = [points[i] for i in ids]
        if det(*tri) == 0:
            k = int(tri[0][0] == tri[1][0])
            a, b, c = (p[k] for p in tri)
            yield ids, tuple(map(abs, (b - c, c - a, a - b)))
    for ids in combinations(range(len(points)), 4):
        ws = tuple(abs(det(*(points[i] for i in ids if i != j))) for j in ids)
        if min(ws) > 0:
            yield ids, ws


def affine(points, rows, base):
    """Interpolate from three points and require equality everywhere."""
    i, j, k = base
    a, b, c = (points[t] for t in base)
    area = det(a, b, c)
    check(area != 0)
    for n, p in enumerate(points):
        aa, bb, cc = det(p, b, c), det(a, p, c), det(a, b, p)
        for row in rows:
            check(row[n] * area == aa * row[i] + bb * row[j] + cc * row[k],
                  "affine", base, n)


def five():
    wins = [0, 0, 0]  # v+2 larger, tie, u+2(u-1)/(v+1) larger
    gap = count = 0
    example = None
    for i in range(12, 33):
        for j in range(max(8, i - 8), i + 1):
            u, v = F(i, 4), F(j, 4)
            pts = ((0, 0), (2, 0), (0, 2), (u, u), (-v, -v))
            cs = dict(circuits(pts))
            key = (0, 1, 2, 3)
            check(set(cs) == {key, (0, 1, 2, 4), (0, 3, 4), (1, 2, 3, 4)})
            check(circuit_bound(cs[key], 0) == u + 2)
            check(max(circuit_bound(ws, 0) for k, ws in cs.items() if k != key) <= v + 2)
            w = cs[key]
            for length in range(1, 5):
                for subset in combinations(range(4), length):
                    if subset != (3,):
                        check(1 + (sum(w) - max(w)) / sum(w[k] for k in subset) <= v + 2)
            y, t = u + 2 * (u - 1) / (v + 1), v + 2
            k = max(y, t)
            wins[1 + int(y > t) - int(y < t)] += 1
            check((k < u + 2) == (u - 2 < v < u))
            gap += int(k < u + 2)

            def from_base(a, b, c):
                return (F(a), F(b), F(c), a + u * (b + c - 2 * a) / 2,
                        a - v * (b + c - 2 * a) / 2)

            main = [from_base(0, 1, 1), from_base(-2 / (v + 1), 1, 1),
                    from_base(-1, 0, 2 / u), from_base(-1, 2 / u, 0)]
            line_t = [-F(x + y0, 2) for x, y0 in pts]
            alt = [line_t, [p + 1 for p in line_t], [p + 1 + p / v for p in line_t]]
            inputs = [main, alt]
            if (u, v) == (3, 2):
                rows = [*main[:2], from_base(-1, 0, 1), from_base(-1, 1, 0)]
                inputs.append(rows)
                example = {"worlds": [list(map(str, row)) for row in rows],
                           "B": str(u + 2), "K": str(k)}
            for idx, worlds in enumerate(inputs):
                affine(pts, worlds, (0, 1, 2))
                check(all(any(row[n] == 0 for row in worlds) for n in range(3)))
                radius = max(abs(d) for row in worlds for d in row)
                check(t <= radius <= k)
                check((idx == 1 and max(row[4] for row in worlds) == t)
                      or (idx != 1 and radius == k), u, v, idx, worlds)
                check_readings(worlds, [F(0)] * 5, F(0), radius)
                count += 1
    return {"pairs": sum(wins), "strict_gaps": gap, "T_tie_Y": wins, "cases": count,
            "example": example}


def grids():
    count = points_checked = relations = small = 0
    pairs = [(1, 1), *product(range(1, 9), range(2, 10))]
    for n, m in pairs:
        g, b = n * m, 1 + n * (m - 1)
        pts = list(product(range(n + 1), range(m + 1)))
        if (n <= m <= 3) or (n, m) == (2, 4):
            cs = set()
            for _, ws in circuits(pts):
                relations += 1
                cs.add(tuple(sorted(ws)))
            check(max(circuit_bound(ws, 0) for ws in cs) == (3 if g == 1 else g + 3))
            small += 1
        else:
            cs = None
        for theta in BUDGETS:
            worlds = [[] for _ in range(4)]
            actions = []
            if theta <= 1 and g > 1:
                base = [(0, 1), (0, 0), (1, m)]
                target, mult = (n, 0), 2 * g + 1
                for x, y in pts:
                    t, x0, y0 = 1 + m * x - y, F(x, n), F(y, m)
                    z = (t, t + F(2 * (t - 1), g), t - 1 + F(t - x, b), t - 1 + x0)
                    o = (2 * t, 2 * t + 2 * x0 - 2 * y0, 2 * t - 2 * y0, 2 * t - 2 + 2 * x0)
                    for row, p, q in zip(worlds, z, o, strict=True):
                        row.append((1 - theta) * p + theta * q)
                    actions.append(theta * (2 * t - 1))
                expected = 3 + g * (1 - theta)
            else:
                base = [(0, 0), (n, 0), (0, m)]
                target, mult = (n, m), 3
                s = min(1 + theta, F(2))
                coefs = [(-s, s, s), (0, s, s), (-s, 0, s), (-s, s, 0)]
                for x, y in pts:
                    x0, y0 = F(x, n), F(y, m)
                    for row, (a, h, k) in zip(worlds, coefs, strict=True):
                        row.append(a + (h - a) * x0 + (k - a) * y0)
                    actions.append(min(theta, F(3, 2)) * (2 * x0 + 2 * y0 - 1))
                expected = 3 if theta <= 1 else max(6 - 3 * theta, F(3, 2))
            ids = tuple(pts.index(pt) for pt in base)
            affine(pts, [*worlds, actions], ids)
            check(all(any(row[i] == 0 for row in worlds) for i in ids))
            # Independently interpolate the target coefficients from areas.
            coeff = sum(abs(F(det(*(base[:k] + [target] + base[k + 1:])), det(*base)))
                        for k in range(3))
            check(coeff == mult)
            high = max(row[pts.index(target)] for row in worlds)
            check(max(high - coeff * theta, high / (1 + coeff)) == expected)
            check_readings(worlds, actions, theta, expected)
            if cs:
                check(max(circuit_bound(ws, theta) for ws in cs) == expected)
            points_checked += len(pts)
            count += 1
    return {"rectangles": len(pairs), "cases": count, "addresses_with_repetition": points_checked,
            "exhaustive_rectangles": small, "minimal_supports": relations}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = {"theta": list(map(str, BUDGETS)), "single": single(), "line": line(),
              "five_strict": five(), "grids": grids()}
    summary = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    path = Path(__file__).with_name("checks.json")
    if args.write:
        path.write_text(summary, encoding="utf-8", newline="\n")
    check(path.read_text(encoding="utf-8") == summary, "checks.json does not match")
    print(summary, end="")


if __name__ == "__main__":
    main()
