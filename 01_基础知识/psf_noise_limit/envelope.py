"""Uniform envelopes for arbitrary budgets between 0 and 2^-10. All comparisons exact."""
from fractions import Fraction as F
import argparse
import json

from limit import (DIR, S, LARGE, SMALL, aligned_bound, check,
                   discover, need, verify)

TARGET = F(1, 10**7)


def numbers(row):
    v, s = row["value"], row["slope"]
    return tuple(F(x) for x in (v[0], v[1], s[0], s[1]))


def gap(a, b, rows):
    """Worst gap between a feasible chord and the minimum of two upper lines."""
    lo, hi, _, top = numbers(rows[a])
    low, high, bottom, _ = numbers(rows[b])
    den = top-bottom
    offset = F(0) if den <= 0 else (high-hi-bottom*F(b-a, S))*S/den
    offset = max(F(0), min(F(b-a), offset))
    upper = min(hi+top*offset/S, high+bottom*(offset+a-b)/S)
    lower = lo+(low-lo)*offset/(b-a)
    return max(hi-lo, high-low, upper-lower), a+round(offset)


def insert(m, edge, a, b, eps, rows, data, same):
    start = rows[a]["k"]
    candidates = range(start, rows[b]["k"]+1)
    for k in candidates:
        try:
            r = discover(m, edge, k, eps)
            row = check(m, edge, k, eps, r, same)
        except ArithmeticError:
            continue
        rows[eps], data[str(eps)] = row, [k, r]
        return
    raise ValueError((m, edge, a, b, eps, candidates))


def build(m, edge, primary, data, search):
    name = f"{m}/{'edge' if edge else 'frame'}"
    rows = {e: primary[name+"/"+key] for e, key in [(0, "0"), (SMALL, "2^-28"),
                                                    (LARGE, "2^-10")]}
    same = aligned_bound(m)
    if search:
        intervals = [(0, SMALL), (SMALL, LARGE)]
        while intervals:
            a, b = intervals.pop()
            err, eps = gap(a, b, rows)
            if err > TARGET:
                if eps <= a or eps >= b:
                    eps = (a+b)//2
                need(a < eps < b and len(rows) < 120)
                insert(m, edge, a, b, eps, rows, data, same)
                intervals.extend(((a, eps), (eps, b)))
    else:
        for key, (k, r) in data.items():
            eps = int(key)
            need(eps not in rows and 0 < eps < LARGE)
            rows[eps] = check(m, edge, k, eps, r, same)
    budgets = sorted(rows)
    errors = [gap(a, b, rows)[0] for a, b in zip(budgets, budgets[1:])]
    need(all(F(0) <= err <= TARGET for err in errors))
    return {"largest_gap_upper": f"0.{-((-max(errors)*10**12)//1):012d}",
            "knots": [[str(eps), rows[eps]["k"], *rows[eps]["value"],
                       *rows[eps]["slope"]] for eps in budgets]}


def evaluate(table, eps):
    """Exact fractions. Pass epsilon as a decimal or rational string."""
    e = F(eps)
    need(0 <= e <= F(1, 1024))
    rows = table["knots"]
    for a, b in zip(rows, rows[1:]):
        x, y = F(a[0])/S, F(b[0])/S
        if x <= e <= y:
            lo = F(a[2])+(F(b[2])-F(a[2]))*(e-x)/(y-x)
            hi = min(F(a[3])+F(a[5])*(e-x), F(b[3])+F(b[4])*(e-y))
            need(0 <= hi-lo <= TARGET)
            return lo, hi
    raise ValueError("outside range")


def run(search=False):
    root = json.loads((DIR/"roots.json").read_text(encoding="utf-8"))
    primary = verify(root)
    need(primary == json.loads((DIR/"results.json").read_text(encoding="utf-8")))
    if not search:
        data = json.loads((DIR/"extra.json").read_text(encoding="utf-8"))
    else:
        data = {}
    tables = {}
    for m in (4, 8):
        for edge in (0, 1):
            key = f"{m}/{'edge' if edge else 'frame'}"
            tables[key] = build(m, edge, primary, data.setdefault(key, {}), search)
    return data, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--epsilon", help="query the saved envelope at a rational epsilon")
    args = parser.parse_args()
    if args.epsilon:
        tables = json.loads((DIR/"envelope.json").read_text(encoding="utf-8"))
        for key, table in tables.items():
            a, b = evaluate(table, args.epsilon)
            print(key, f"[{a*10**12//1}, {-((-b*10**12)//1)}] / 10^12")
    else:
        roots, tables = run(args.search)
        print(json.dumps(roots if args.search else tables, indent=2))
