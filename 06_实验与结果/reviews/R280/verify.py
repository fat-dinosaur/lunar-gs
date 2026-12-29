"""Public R280 bookkeeping only. No scientific Python packages or image access."""
from collections import Counter
from hashlib import sha256
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
PAIRS = [f"{s}_{l}" for s in "ABC" for l in (30, 270)]
LABELS = ["all", "lower", "band", "other", "unresolved"]
GROUP = ["pair", "scope", "label", "layer"]


def check(test, tag):
    if not test:
        raise ValueError(tag)


def index(file, cols):
    with (HERE/(file+".csv")).open(encoding="utf-8", newline="") as f:
        items = list(csv.DictReader(f))
    rows = {tuple(r[k] for k in cols):r for r in items}
    check(len(rows) == len(items), file+" keys")
    return rows


def count(row, *keys):
    nums = [int(row[k]) for k in keys]
    check(min(nums) >= 0, keys)
    return sum(nums)


def partition(table, fields, key, subsets):
    for field in fields:
        check(count(table[key], field) == sum(count(table[t], field) for t in subsets), (key, field))


def check_partition(table, fields):
    for key in table:
        pair, scope, tag, layer, *end = key
        if tag == "all":
            partition(table, fields, key, [(pair, scope, t, layer, *end) for t in LABELS[1:]])
        if pair == "pooled":
            partition(table, fields, key, [(p, scope, tag, layer, *end) for p in PAIRS])
        if layer == "all" and scope == "main" and len(key) <= 6:
            partition(table, fields, key,
                      [(pair, scope, tag, g, *end) for g in ("jump", "smooth", "unknown")])


def quality(row):
    n = count(row, "n")
    check(n == count(row, "absent", "missing", "zero", "low", "valid"), "support partition")
    check(0 <= count(row, "lt03") <= int(row["valid"]) <= int(row["nonflat"]) <= n and
          count(row, "strict") <= int(row["valid"]), "thresholds")
    for flag, med in (("valid", "median"), ("strict", "med_strict"), ("nonflat", "med_nonflat")):
        check((-1 <= float(row[med]) <= 1) if int(row[flag]) else row[med] == "", "median")


def triple(row, ctrl=False):
    n = count(row, "common")
    check(n <= int(row["n"]), "coverage")
    for tag in (("Q_minus8", "Q_plus8") if ctrl else ("S_Q", "P_Q")):
        check(n == count(row, *(tag+"_"+k for k in ("wins", "ties", "losses"))), tag)
    for h in (("Q", "minus8", "plus8") if ctrl else "QSP"):
        check(count(row, h+"_lt03") <= n, h)
        val = row[h+"_median"]
        check((-1 <= float(val) <= 1) if n else val == "", "median")
    if ctrl:
        verdict = "small" if n < 500 else "pass" if all(
            float(row["Q_median"]) > float(row[s+"_median"]) and float(row["Q_"+s+"_med"]) > 0
            for s in ("minus8", "plus8")) else "fail"
        check(row["verdict"] == verdict, "control verdict")


def public():
    census = index("census", GROUP[:3])
    full = index("full_q", ["pair", "label"])
    overlap = index("overlap", ["site", "label"])
    q = index("quality", GROUP+["light", "method"])
    m = index("matched", GROUP+["light", "match"])
    c = index("controls", GROUP+["light"])
    rep = index("repeat", GROUP)
    sens = index("sensitivity", GROUP+["light", "match", "threshold"])
    expected = [105, 30, 15, 1720, 688, 344, 172, 456]
    check([len(t) for t in (census, full, overlap, q, m, c, rep, sens)] == expected, "table sizes")
    for (pair, scope, label), row in census.items():
        check(int(row["n"]) == count(row, "no_scan", "scan_not_q", "q") and
              int(row["q"]) == count(row, "no_pred", "scored"), "census")
        if label == "all":
            partition(census, ["n", "q", "scored"], (pair, scope, label),
                      [(pair, scope, s) for s in LABELS[1:]])
        if scope == "strips":
            check(row["scored"] == rep[pair, "main", label, "all"]["n"], "old address")
        if scope == "frame":
            check(row["q"] == full[pair, label]["n"], "whole Q")
        if scope in ("anchors", "high"):
            for suffix, field in (("_q", "q"), ("_no_q", None)):
                g = (pair, scope + suffix, label, "all")
                size = int(row["q"]) if field else int(row["n"])-int(row["q"])
                check(int(rep[g]["n"]) == size, "anchor partition")
                for lamp in ("same", "swap"):
                    check(int(q[*g, lamp, "Q"]["absent"]) == (0 if field else size), "anchor Q")
        if scope == "block":
            check(row["q"] == row["n"] == rep[pair, scope, label, "all"]["n"], "block")
    for (site, label), row in overlap.items():
        for field, suffix in (("first", "_30"), ("second", "_270")):
            check(row[field] == census[site+suffix, "strips", label]["scored"] and
                  count(row, "both") <= int(row[field]), "two original masks")
        if label == "all":
            partition(overlap, ["first", "second", "both"], (site, label),
                      [(site, lab) for lab in LABELS[1:]])
    for scope, n, ref in (("block", 1407, 1407), ("anchors", 37179, 11505), ("high", 1983, 75)):
        row = census["B_270", scope, "all"]
        check((int(row["n"]), int(row["q"])) == (n, ref), "B_270")
    check(sum(int(census[p, "strips", "all"]["q"]) for p in PAIRS) == 1768892, "strip Q")
    check(sum(int(overlap[s, "all"]["both"]) for s in "ABC") == 554767, "common original addresses")
    check(int(rep["pooled", "main", "all", "all"]["n"]) == 1420202, "main denominator")
    for row in [*q.values(), *full.values()]:
        quality(row)
    for row in [*m.values(), *sens.values()]:
        triple(row)
    for row in c.values():
        triple(row, True)
    for g, row in rep.items():
        for h in "SP":
            check(count(row, h+"_over_Q", "Q_over_"+h) <= int(row["common"]), "strong support")
        for lamp in ("same", "swap"):
            key = (*g, lamp)
            each = m[*key, "one"]
            both = m[*key, "both"]
            check(row["common"] == both["common"] and row["n"] == each["n"] == both["n"], "repeat")
            for method in "QSP":
                single = q[*key, method]
                check(single["n"] == row["n"] and int(both["common"]) <= int(each["common"]) <=
                      int(single["valid"]) and int(both[method+"_lt03"]) <= int(each[method+"_lt03"])
                      <= int(single["lt03"]), "nested")
            check(int(c[key]["common"]) <= min(int(q[*key, h]["valid"]) for h in ("Q", "minus8", "plus8")),
                  "controls")
            for rule in ("one", "both"):
                suffix = (*key, rule)
                if (*suffix, "strict") in sens:
                    check(int(sens[*suffix, "strict"]["common"]) <= int(m[suffix]["common"]) <=
                          int(sens[*suffix, "nonflat"]["common"]), "sensitivity")
    check_partition(q, "n absent missing zero low valid lt03 strict dark nonflat".split())
    check_partition(rep, "n common Q_over_S S_over_Q Q_over_P P_over_Q".split())
    for table in (m, c, sens):
        check_partition(table, [k for k in next(iter(table.values())) if k in ("n", "common")
                                or k.endswith(("_wins", "_losses", "_ties", "_lt03"))])
    sample = index("check/sample", ["pair", "light", "method"])
    check(len(sample) == 36 and sum(int(sample[p, "same", "Q"]["n"]) for p in PAIRS) == 1952, "sample")
    print("Q versus both controls, main and lower:",
          dict(Counter(c[p, "main", t, "all", l]["verdict"] for p in PAIRS
                       for t in ("all", "lower") for l in ("same", "swap"))))
    print("Pooled rows: light, threshold, eligibility, denominator, <.3 counts for Q S P")
    for light in ("same", "swap"):
        for threshold in ("nonflat", "primary", "strict"):
            vectors = {}
            for rule in ("one", "both"):
                k = ("pooled", "main", "all", "all", light, rule)
                v = m[k] if threshold == "primary" else sens[*k, threshold]
                vectors[rule] = [int(v[h]) for h in ("common", "Q_lt03", "S_lt03", "P_lt03")]
            vectors["only"] = [a-b for a, b in zip(vectors["one"], vectors["both"])]
            for tag, values in vectors.items():
                check(all(0 <= z <= values[0] for z in values), "difference")
                print(light, threshold, tag, *values)
    print("R280 public count check PASS")


if __name__ == "__main__":
    for line in (HERE/"SHA256SUMS").read_text("utf8").splitlines():
        expected, path = line.split("  ")
        check(sha256((HERE/path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, path)
    public()
