"""Reproduce R255 from this directory. No R252 code, output or datasets are loaded."""
import argparse
import json
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

from adversary import challenge, circuits
from radii import pair

TARGET = Path(__file__).with_name("audit.json")
HALF = F(3, 2)
EPS = F(1, 100003)
BUDGETS = (F(0), EPS, F(1, 7), F(1, 2), F(13, 17), 1-EPS, F(1), 1+EPS,
           F(6, 5), HALF-EPS, HALF, HALF+EPS, F(2), F(10**6))
result = {"upper": {}, "direct": {}, "controls": {}}


def upper(name, rows, low, high):
    stats = challenge(rows, low, high)
    assert stats["supports"] > 0 and all(F(x) <= 0 for x in stats["max_excess"]), (name, stats)
    result["upper"][name] = stats


def verify(group, rows, worlds, tau, target, r=1):
    obs = pair(rows, worlds, tau)
    assert obs == (r, target), (group, rows[:4], worlds, tau, target, obs)
    info = result["direct"].setdefault(group, {"pairs": 0, "addresses": 0})
    info["pairs"] += 1
    info["addresses"] += len(rows)


def grid_rows(n, m):
    return [(1, x, y) for x, y in product(range(n+1), range(m+1))]


def grid_worlds(n, m, t, *, interpolate=False):
    if t > 1 or (t == 1 and not interpolate) or n*m == 1:
        s = min(2, 1+t)
        for a, b, c in ((-s, s, s), (0, s, s), (-s, 0, s), (-s, s, 0)):
            yield a, F(b-a, n), F(c-a, m)
        return
    # Coordinates in order (long enough second axis) and converted back after.
    swap = m == 1
    if swap:
        n, m = m, n
    g = n*m
    b = g+1-n
    start = [(1, m, -1), (1, m+F(2, n), -1-F(2, g)),
             (F(1, b), m+F(m-1, b), -1-F(1, b)), (0, m+F(1, n), -1)]
    end = [(2, 2*m, -2), (2, 2*m+F(2, n), -2-F(2, m)),
           (2, 2*m, -2-F(2, m)), (0, 2*m+F(2, n), -2)]
    for d, e in zip(start, end):
        a, x, y = [(1-t)*u+t*v for u, v in zip(d, e)]
        yield (a, y, x) if swap else (a, x, y)


def grids():
    shapes = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)]
    for n, m in shapes:
        bound = 3 if n*m == 1 else 3+n*m
        upper(f"grid {n}x{m}", grid_rows(n, m), [(0, bound), (1, 3)], [(1, 3), (HALF, HALF)])
    for n, m in shapes + [(2, 1), (3, 2), (3, 3), (4, 4), (11, 1), (1, 17), (7, 9)]:
        rows = grid_rows(n, m)
        for t in BUDGETS:
            if t <= 1:
                value = 3 if n*m == 1 else 3+n*m*(1-t)
            else:
                value = max(HALF, 6-3*t)
            verify("grid", rows, list(grid_worlds(n, m, t)), t, value)
        if n*m > 1:
            verify("grid second witness at 1", rows,
                   list(grid_worlds(n, m, F(1), interpolate=True)), 1, 3)
    # Lower only the left endpoint at theta=0 by epsilon.
    bad = challenge(grid_rows(1, 2), [(0, 5-EPS), (1, 3)], [(1, 3), (HALF, HALF)])
    assert F(bad["max_excess"][0]) > 0
    result["controls"]["lowered grid 1x2"] = bad


def five():
    for u, v in ((3, 2), (3, 3), (4, 2), (4, 4), (5, 4), (F(22, 5), 3),
                 (F(11, 3), F(7, 3)), (99, 98), (3, 3-EPS), (4, 2+EPS)):
        k = max(v+2, u+F(2*(u-1), v+1))
        rows = [(1, 0, 0), (1, 2, 0), (1, 0, 2), (1, u, u), (1, -v, -v)]
        upper(f"five {u},{v}", rows, [(0, k), (1, k)], [(1, k)])
        d = F(2, v+1)
        worlds = [(0, F(1, 2), F(1, 2)), (-d, (1+d)/2, (1+d)/2),
                  (-1, F(1, 2), F(1, 2)+F(1, u)), (-1, F(1, 2)+F(1, u), F(1, 2))]
        verify("five", rows, worlds, 0, k)
        e = -F(1, 2)
        alt = [(0, e, e), (1, e, e), (1, e+e/v, e+e/v)]
        verify("five alternate", rows, alt, 0, max(v+2, u+F(u, v)-1))
        if (u, v) == (3, 2):
            special = worlds[:2] + [(-1, F(1, 2), 1), (-1, 1, F(1, 2))]
            verify("five integer", rows, special, 0, k)
            bad = challenge(rows, [(0, k), (1, k)], [(1, k)], omit_last=True)
            assert F(bad["max_excess"][0]) > 0
            result["controls"]["omit fifth diameter"] = bad
            # Deleting T permits a strict solution with value 5.
            upper("delete T", rows[:-1], [(0, 5), (1, 5)], [(1, 5)])
            direct = [(0, F(1, 2), F(1, 2)), (-1, 1, 1),
                      (-1, F(1, 2), 1), (-1, 1, F(1, 2))]
            verify("delete T", rows[:-1], direct, 0, 5)
            # The two worlds at indices 0 and 1 alone violate the removed width limit.
            vals = [a-2*x-2*y for a, x, y in direct]
            assert max(vals)-min(vals) == 3
            result["controls"]["deleted T width"] = str(max(vals)-min(vals))


def lines():
    sets = [(-1, 0, 1, 2), (0, 1, 3), (-2, 0, 1, 3), (0, 1, F(5, 3), F(7, 3)),
            (-10, 0, 1, 11), (0, EPS, 3, 4, 11), (-11, F(-4, 3), -1, 2, 3, 5)]
    for ix, addresses in enumerate(sets):
        triples = [(F(c-a, min(c-b, b-a)), a, b, c) for a, b, c in combinations(addresses, 3)]
        m = max(x[0] for x in triples)
        rows = [(1, x) for x in addresses]
        upper(f"line {ix}", rows, [(0, m+1), (1, 1)], [(1, 1)])
        for span, a, b, c in triples:
            if m != span:
                continue
            origin = a if b-a <= c-b else c
            scaled = [(1, F(x-origin, b-origin)) for x in addresses]
            for t in BUDGETS:
                s, d = 1+t, (1-t)/(m-1)
                worlds = [(-s, s), (0, s), (-d, s+d)] if t <= 1 else [(-1, 0), (1, 0)]
                verify("line", scaled, worlds, t, 1+m*max(0, 1-t))


def singles():
    for items in ((1, 1), (1, 2), (F(3, 2), 1), (F(3, 2), F(3, 2), 1), (7, 2, 1),
                  (2-EPS, 1), (2+EPS, 1), (1, 1, 1, 1), (F(11, 7), F(97, 11), F(8, 3))):
        b = tuple(map(F, items))
        p = len(b)
        rows = [b] + [tuple(int(i == j) for i in range(p)) for j in range(p)]
        total, d = sum(b), max(b)
        q = total-d
        cap = 2*(q+1)
        plateau = max(1, cap/(total+1))
        low = sorted({F(0), F(1)} | {x for x in (2/d-1, (q+1)/d) if 0 < x < 1})
        high = sorted({F(1), max(1, (cap-plateau)/total)})

        def target(t):
            if t <= 1:
                return max(1, min(total, q+2-d*t))
            return max(plateau, cap-total*t)

        upper(f"single {','.join(map(str, b))}", rows, [(t, target(t)) for t in low],
              [(t, target(t)) for t in high])
        for t in sorted(set(BUDGETS) | set(low) | set(high)):
            if t <= 1:
                s = 1+t
                v = (q*s+min(2, d*s))/total
                worlds = [[0 if j == i else q*s/(total-bi) for j in range(p)]
                          for i, bi in enumerate(b)] + [[v]*p]
                verify("single", rows, worlds, t, target(t))
            if t >= 1:
                worlds = [[0 if i == j else cap/(1+total-bj) for i in range(1, p+1)]
                          for j, bj in enumerate((F(1),)+b)]
                group = "single second witness at 1" if t == 1 else "single"
                verify(group, rows, worlds, t, target(t))


def edge_cases():
    rows = [(0,), (1,), (1,), (-2,)]
    assert {ids for ids, _ in circuits(rows)} == {(0,), (1, 2), (1, 3), (2, 3)}
    assert list(circuits([(1,)])) == []
    for t in BUDGETS:
        verify("degenerate", [(0,)], [(0,)], t, 0, r=0)
        verify("degenerate", [(1,)], [(-1,), (1,)], t, 1)
        verify("degenerate", rows, [(-F(1, 2),), (F(1, 2),)], t, 1)
        verify("degenerate", rows, [(5,)], t, 0, r=0)
        # Test extra free output outside the support and a nonzero common reading.
        extended = [(1, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        s = min(2, 1+t)
        ext = [(s, s, -4), (s, 0, -4), (0, s, -4)]
        verify("free row", extended, ext, t, 2 if t <= 1 else max(F(4, 3), 4-2*t))
        # The parameter matrix changes and every other row changes sign.
        grid = grid_rows(1, 2)
        altered = [(s, s*(2*x+y), s*(x+y)) for (_, x, y), s in
                   zip(grid, (1, -1, 1, -1, 1, -1))]
        worlds = [(a, b-c, 2*c-b) for a, b, c in grid_worlds(1, 2, t)]
        verify("basis and signs", altered, worlds, t, 5-2*t if t <= 1 else max(HALF, 6-3*t))
    upper("basis and signs", altered, [(0, 5), (1, 3)], [(1, 3), (HALF, HALF)])


def main():
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for check in (edge_cases, lines, singles, five, grids):
        check()
        print(check.__name__, "ok", flush=True)
    result["budgets"] = list(map(str, BUDGETS))
    result["upper_total"] = {
        field: sum(x[field] for x in result["upper"].values()) for field in ("lp", "supports")}
    result["direct_total"] = {
        field: sum(x[field] for x in result["direct"].values()) for field in ("pairs", "addresses")}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.write:
        TARGET.write_text(text, encoding="utf-8", newline="\n")
    elif TARGET.read_text(encoding="utf-8") != text:
        raise AssertionError("summary mismatch")
    print(result["upper_total"], result["direct_total"])


if __name__ == "__main__":
    main()
