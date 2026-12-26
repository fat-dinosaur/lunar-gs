"""Piecewise-linear audit. All knots, line intersections, and extrema are exact fractions."""
from noisy import F, RAW, S, require, certify, newton

E = F(1, 1024)


def decimal(x, up=False, n=18):
    p = 10**n
    m = -((-p*x)//1) if up else (p*x)//1
    return ("-" if m < 0 else "")+f"{abs(m)//p}.{abs(m)%p:0{n}d}"


def evaluate(line, x):
    return line[0]+line[1]*x


def through(x, y, slope):
    return y-slope*x, slope


def span(row0, row1):
    x, y = F(row0[0])/RAW, F(row1[0])/RAW
    require(0 <= x < y <= E, "ordered span")
    l0, l1 = F(row0[2]), F(row1[2])
    chord = through(x, l0, (l1-l0)/(y-x))
    upper = (through(x, F(row0[3]), F(row0[5])), through(y, F(row1[3]), F(row1[4])))
    knots = {x, y}
    d = upper[0][1]-upper[1][1]
    if d:
        cross = (upper[1][0]-upper[0][0])/d
        if x < cross < y:
            knots.add(cross)
    return (x, y), sorted(knots), chord, upper


def value(piece, e):
    return evaluate(piece[2], e), min(evaluate(x, e) for x in piece[3])


def bounds(pieces, e):
    vals = [value(p, e) for p in pieces if p[0][0] <= e <= p[0][1]]
    require(bool(vals), "missing budget")
    # At a shared endpoint take the weaker pair, testing both neighboring rules.
    return min(x for x, _ in vals), max(y for _, y in vals)


def verify_axis(source, aligned):
    diff = {}
    record, grids = {}, {}
    for key, t in source.items():
        rows = t["knots"]
        parts = [span(a, b) for a, b in zip(rows, rows[1:])]
        require(parts[0][0][0] == 0 and parts[-1][0][1] == E and
                all(p[0][1] == q[0][0] for p, q in zip(parts, parts[1:])), "lost interval")
        grids[key] = parts
        report = []
        for p in parts:
            gaps = {x: value(p, x)[1]-value(p, x)[0] for x in p[1]}
            peak = max(gaps, key=gaps.get)
            require(min(gaps.values()) >= 0 and gaps[peak] <= F(t["largest_gap_upper"]) <= F(1, 10**7),
                    "envelope failure")
            report.append(dict(interval=list(map(str, p[0])), has_inside_knot=len(p[1]) == 3,
                               maximum_at=str(peak), gap=str(gaps[peak]), upper=decimal(gaps[peak], True)))
        worst = max(report, key=lambda r: F(r["gap"]))
        r = dict(worst=worst, segments=report)
        x = F(1, 4096)
        y, z = bounds(parts, x)
        r["query_1_4096"] = [decimal(y), decimal(z, True)]
        record[key] = r
    for m in ("4", "8"):
        a, b = grids[m+"/edge"], grids[m+"/frame"]
        # Includes every possible break of either piece, not just the 52 listed epsilons.
        test = sorted({x for p in a+b for x in p[1]})
        delta = {x: bounds(a, x)[0]-bounds(b, x)[1] for x in test}
        guard = F(aligned[m]["c0"][1]), F(aligned[m]["c1"][1])
        slack = {x: bounds(a, x)[0]-evaluate(guard, x) for x in test}
        require(min(delta.values()) > 0 and min(slack.values()) > 0, "branch ordering")
        diff[m] = dict(cuts=len(test), M_minus_star_lower=decimal(min(delta.values())),
                       M_minus_star_at=str(min(delta, key=delta.get)),
                       M_minus_aligned_bound_lower=decimal(min(slack.values())))
    return record, diff, grids


def offgrid(curves, graphs, grids):
    # This extra solve uses a fresh equidistant seed, with no input knots.
    e = F(1, 3000)
    out = {}
    for key, seq in curves.items():
        m, h = int(key[0]), int(key.endswith("edge"))
        require(all(F(node.e, S) != e for _, node, _ in seq), "not off-grid")
        require(all(not (F(c["epsilon"][0]) <= e <= F(c["epsilon"][1]))
                    for c in graphs[key]["crossings"]), "unresolved query")
        k = sum(F(c["epsilon"][1]) < e for c in graphs[key]["crossings"])
        budget = S//3000
        require(F(budget, S) == e, "budget scale")
        center = newton([j*S+S//4 for j in range(1, m+1)], budget, h, k)
        row = certify(center, budget, h, k)
        l, u = bounds(grids[key], e)
        require(l <= F(row["value"][0]) <= F(row["value"][1]) <= u, "off-grid")
        out[key] = dict(k=k, value=row["value"], slopes=row["slope"], knots=center,
                        original_bounds=[decimal(l), decimal(u, True)])
    return out
