"""独立轻量复算器。只用 Python 标准库，无需重跑 Monte Carlo。"""
from __future__ import annotations

import argparse
import csv
import io
import json
from hashlib import sha256
from math import isfinite, log, sqrt
from statistics import NormalDist
import sys

from reference import finite_ref, limit_ref, sf
from schema import CASES, CUTS, FAMILIES, HALF, HEADERS, K_GRID, N, ROOT, TOL, Z95


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def same(a, b, context):
    require(abs(a-b) <= TOL, (context, a, b))


def number(x):
    v = float(x)
    require(isfinite(v), x)
    return v


def integer(x):
    require(x.isascii() and x.isdigit() and str(int(x)) == x and int(x) <= N, x)
    return int(x)


def rows(tables, name):
    src = csv.reader(io.StringIO(tables[name].decode("ascii")), strict=True)
    fields = HEADERS[name].split()
    require(next(src, None) == fields, name)
    return [dict(zip(fields, row, strict=True)) for row in src]


def finite_tests(tables):
    data = rows(tables, "finite.csv")
    expected = [(i, t) for i in range(1, 17) for t in CUTS]
    lookup, gaps, errors, returns = {}, [], [], []
    equal_left = equal_right = strict_both = 0
    for key, row in zip(expected, data, strict=True):
        i, t = key
        require((integer(row["case"]), row["cut"]) == key, key)
        c, p, f, pa, fa = (number(row[n]) for n in HEADERS["finite.csv"].split()[2:])
        require(0 <= p <= 1 and 0 <= f <= 1 and 0 <= pa <= 1 and 0 <= fa <= 1, key)
        q = sf(c)
        require(q <= p+TOL and p <= f+TOL, key)
        gaps.extend((abs(pa-p), abs(fa-f)))
        pc, fc = finite_ref(i, c)
        errors.extend((abs(pc-p), abs(fc-f)))
        for a, b in ((p, pa), (f, fa), (pc, p), (fc, f)):
            same(a, b, key)
        m = {12: 16, 13: 16, 14: 64}.get(i, 2)
        if t in ("compressed", "all"):
            prob = p if t == "compressed" else f
            same(prob, .05, key)
            returns.append(abs(prob-.05))
        else:
            same(c, {"neg": -.5, "zero": 0., "naive": Z95,
                     "bonf": NormalDist().inv_cdf(1-.05/m)}[t], key)
        if c > 0:
            left, right = i in (4, 5, 12, 15), i in (1, 6, 7, 8, 9, 10, 15, 16)
            require(abs(p-q) <= TOL if left else p-q > TOL, ("left", key))
            require(abs(f-p) <= TOL if right else f-p > TOL, ("right", key))
            if t == "naive":
                equal_left += left
                equal_right += right
                strict_both += not left and not right
        lookup[key] = c, p, f
    for i in range(1, 17):
        levels = [lookup[i, t][0] for t in CUTS]
        require(all(x <= y+TOL for x, y in zip(levels, levels[1:])), (i, "cut order"))
    return lookup, dict(rows=len(data), max_dual_gap=max(gaps), max_reference_gap=max(errors),
                        max_quantile_gap=max(returns), equal_single=equal_left,
                        equal_all=equal_right, strict_both=strict_both)


def limit_tests(tables, finite):
    expected = [(k, fam, t) for k in K_GRID for fam in FAMILIES for t in CUTS[:3]]
    data = rows(tables, "limits.csv")
    gaps, errors, widths, deviations = [], [], [], {}
    for key, x in zip(expected, data, strict=True):
        k, fam, t = key
        require((x["k"], x["family"], x["cut"]) == (str(k), fam, t), key)
        L = k*log(2)
        same(number(x["log_m"]), L, key)
        c = (-.5, 0., Z95)[CUTS.index(t)]
        targets = limit_ref(k, fam, c)
        for field, goal in zip(("lambda", "width", "p", "p_limit", "mills_lo", "mills_hi"),
                               targets, strict=True):
            if goal is None:
                require(x[field] == "", key)
            else:
                value = number(x[field])
                same(value, goal, (key, field))
                if field == "p":
                    errors.append(abs(value-goal))
                if field == "width":
                    widths.append(abs(value-goal))
        p, alt = number(x["p"]), number(x["p_alt"])
        require(0 <= p <= 1 and 0 <= alt <= 1, key)
        gaps.append(abs(p-alt))
        same(p, alt, key)
        if fam == "same":
            same(p, sf(c), key)
        elif fam == "aligned":
            require(p > sf(c), key)
        else:
            require(number(x["mills_lo"])-TOL <= p <= number(x["mills_hi"])+TOL, key)
        if k == 4 and fam == "constant":
            same(finite[13, t][1], p, key)
        if k == K_GRID[-1] and t == "naive":
            deviations[fam] = p-number(x["p_limit"])
    return dict(rows=len(data), max_dual_gap=max(gaps), max_reference_gap=max(errors),
                max_width_gap=max(widths), last_naive_minus_limit=deviations)


def rate_se(x):
    p = x/N
    return p, sqrt(p*(1-p)/N)


def monte_carlo(tables, finite, rate_output=None):
    comparisons, upper, failures = [], [], []
    def test(key, count, target, bound=False):
        delta = count/N-target
        gap = delta if bound else abs(delta)
        (upper if bound else comparisons).append((gap, key))
        if gap > HALF+TOL:
            failures.append((key, count, target, delta))

    if rate_output:
        rate_output.writerow(["case", "cut", "metric", "n", "count", "rate", "se"])
    def report(i, t, name, count):
        if rate_output:
            rate_output.writerow([i, t, name, N, count, *rate_se(count)])

    for key, row in zip(finite, rows(tables, "hits.csv"), strict=True):
        i, t = key
        require((integer(row["case"]), row["cut"]) == key and integer(row["n"]) == N, key)
        h = {}
        for field in HEADERS["hits.csv"].split()[3:]:
            if field in ("pearson", "p_first", "p_hit_first") and not 7 <= i <= 10:
                require(row[field] == "", (key, field))
            else:
                h[field] = integer(row[field])
                report(i, t, field, h[field])
        c, p, f = finite[key]
        q = sf(c)
        for field, target in (("comp", p), ("all", f),
                              ("fixed", sf(c+.2) if i == 11 else q)):
            test((*key, field), h[field], target)
        for field in ("attack", "noise", "fixed", "frozen", "visible", "pearson"):
            if field in h:
                test((*key, field), h[field], p, True)
        if i not in (10, 11):
            require(h["attack"] == h["noise"] == h["observed"], key)
            test((*key, "attack"), h["attack"], p)
        else:
            require(h["attack"] <= min(h["noise"], h["observed"]), key)
            require(h["attack"] == h["a_hit_first"], key)
        if i == 10:
            test((*key, "attack"), h["attack"], q)
            test((*key, "noise"), h["noise"], q+(1-q)*q)
            test((*key, "observed"), h["observed"], q+(1-q)*sf(c-1))
        if 7 <= i <= 10:
            # P 在负阈值处也须扣掉被选二规则移走的第一项事件。
            a = {7: 0., 8: 2., 9: -2., 10: 0.}[i]
            pp = q+.5*sf(-a)*sf(abs(c)) if i != 10 else q-.5*max(q-.5, 0.)
            test((*key, "pearson"), h["pearson"], pp)
            require(h["p_hit_first"] <= min(h["pearson"], h["p_first"]), key)
            require(h["pearson"]-h["p_hit_first"] <= N-h["p_first"], key)
            require(h["a_first"] == h["a_hit_first"] == h["fixed"], key)
        require(h["a_hit_first"] <= min(h["attack"], h["a_first"]), key)
        require(h["attack"]-h["a_hit_first"] <= N-h["a_first"], key)
        require(h["attack"]-h["frozen"] == h["gain"]-h["loss"], key)
        require(h["gain"]+h["loss"] <= h["changed"], key)
        if t == "naive" or i in (4, 5, 12, 13, 14, 15):
            require(not h["changed"], key)
        if i in (4, 5, 12, 15):
            require(h["fixed"] == h["visible"] == h["attack"] and h["a_first"] == N, key)
        if i in (13, 14):
            require(h["visible"] == h["attack"], key)

    hist = []
    for k, row in zip(range(21), rows(tables, "ranks.csv"), strict=True):
        require(integer(row["k"]) == k, k)
        hist.append(integer(row["count"]))
    require(sum(hist) == N, "rank denominator")
    for n, name in ((1, "plus_one"), (2, "raw")):
        count = sum(hist[:n])
        test((13, "rank", name), count, n/21)
        report(13, "rank", name, count)
    require(len(comparisons)+len(upper) <= 2048, "Hoeffding budget")
    require(not failures, ("MC failures", failures))
    return dict(n=N, independent_vectors=N*len(CASES), equalities=len(comparisons),
                bounds=len(upper), half_width=HALF, max_abs_gap=max(comparisons),
                max_upper_excess=max(upper), failures=len(failures),
                rank_plus_one=hist[0], rank_raw=hist[0]+hist[1])


def evaluate(tables, rate_output=None):
    """验证传入的四张表。诊断值只保留足够跨平台复核的位数。"""
    require(tables.keys() == HEADERS.keys(), "file set")
    tables = {f: b.replace(b"\r\n", b"\n") for f, b in tables.items()}
    finite, report = finite_tests(tables)
    return {"study": "E035", "finite": report, "limits": limit_tests(tables, finite),
            "mc": monte_carlo(tables, finite, rate_output),
            "sha256_lf": {f: sha256(b).hexdigest() for f, b in tables.items()}}


def canonical(x):
    if isinstance(x, float):
        return float(format(x, ".12g"))
    if isinstance(x, dict):
        return {k: canonical(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [canonical(v) for v in x]
    return x


def verify(root=ROOT, rate_output=None):
    record = canonical(evaluate({f: (root / f).read_bytes() for f in HEADERS}, rate_output))
    saved = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    # 仅独立参照积分的末位可随系统 libm 改变。文件散列和其他字段逐项相等。
    for section, field in (("finite", "max_reference_gap"),
                           ("limits", "max_reference_gap"), ("limits", "max_width_gap")):
        v = saved[section][field]
        require(0 <= v <= TOL and abs(v-record[section][field]) <= 5e-14,
                (section, field))
        record[section][field] = v
    require(record == saved, "summary or table digest changed")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--rates", action="store_true")
    args = parser.parse_args()
    if args.save:
        record = canonical(evaluate({f: (ROOT / f).read_bytes() for f in HEADERS}))
        with (ROOT / "summary.json").open("x", encoding="utf-8", newline="\n") as dst:
            dst.write(json.dumps(record, indent=2, sort_keys=True)+"\n")
    else:
        record = verify(rate_output=csv.writer(sys.stdout, lineterminator="\n")
                        if args.rates else None)
    if not args.rates:
        print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
