"""R059 independent E018 request-table scorer. Standard library, no batch I/O."""
import csv
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

ALGORITHMS = ("direct", "lagrange6", "spline", "gs_box", "bspline_box",
              "gs_fit", "bspline_fit", "gs_mass")
FLAGS = ("ok", "flat", "weak_gradient", "ambiguous", "numerical_failure", "collocation_failed")
TYPES = ("step", "mixed", "segments", "crater", "weak", "flat")
SHIFT64 = (-1, 1, -8, 8, -24, 24)
BOXES = ("dual", "cone", "chord", "joint")
VARIANTS = ("", "_p", "_s1", "_s2")
TEST_AGAINST = ("direct_p", "spline_p", "lagrange6_p", "bspline_fit_p", "mid")
NAMES = ("near", "mid") + tuple(a+k for a in ALGORITHMS for k in VARIANTS)
HEADER = (("key", "group", "case", "m", "level", "eps", "d")
          + tuple(b+s for b in BOXES for s in ("_lo", "_hi")) + ("near", "mid")
          + tuple(a+k for a in ALGORITHMS for k in ("_status", *VARIANTS)))
VOTES = ("group", "directions", "H1", "H2", "H3", "joint_width", "near_mae", "gs_fit_p_mae",
         *(b+"_minus_joint" for b in BOXES[:3]), *(x+"_minus_gs_fit_p" for x in TEST_AGAINST))
# Every finite binary64, including subnormals, has an integral representation in this unit.
U = 1 << 1074
HALF = U // 2


def require(test, msg):
    if not test:
        raise ValueError(msg)


def lift(x):
    v = float(x)
    require(math.isfinite(v), "nonfinite number")
    a, b = v.as_integer_ratio()
    return a << (1075-b.bit_length())


def between(x, a, b):
    # Median formulation also works for a>b.
    return sorted((a, b, x))[1]


def validate(raw, g, c, m):
    level, shift, noise = TYPES[c//12], SHIFT64[c//2 % 6], (28, 10)[c % 2]
    require((raw["group"], raw["case"], raw["m"], raw["level"]) ==
            (str(g), str(c), str(m), level), "layout, order or level")
    d = shift*(U//64)
    require(lift(raw["d"]) == d and lift(raw["eps"]) == U >> noise, "truth or noise cell")
    data = {k: lift(raw[k]) for k in HEADER[7:] if not k.endswith("_status")}
    data.update(d=d, key=raw["key"], group=g, case=c, m=m, level=level, noise=noise)
    left, right = -HALF, HALF
    for box, power in zip(BOXES, (11, 35, 40, 40), strict=True):
        a, b = data[box+"_lo"], data[box+"_hi"]
        require(-HALF <= a <= d <= b <= HALF, box+" misses truth or out of domain")
        require(not a % (U >> power) and not b % (U >> power), box+" tick grid")
        require(level != "flat" or (a == -HALF and b == HALF), box+" flat area")
        if box == "joint":
            require((a, b) == (left, right), "intersection")
        else:
            left, right = max(left, a), min(right, b)
        require(not ((a > 0 and d <= 0) or (b < 0 and d >= 0)), "wrong direction")
    target = left if left > 0 else (right if right < 0 else 0)
    require(data["near"] == target and 2*data["mid"] == left+right, "near or midpoint")
    require(min(d, 0) <= target <= max(d, 0), "unsafe nearest step")
    statuses = []
    for method in ALGORITHMS:
        field = method+"_status"
        tag = data[field] = raw[field]
        statuses.append(tag)
        allowed = (("ok", "flat", "weak_gradient") if method == "direct"
                   else ("ok", "flat", "ambiguous", "numerical_failure"))
        if method in ("gs_fit", "bspline_fit"):
            allowed += ("collocation_failed",)
        require(tag in allowed, "incompatible status "+method)
        x, projected, once, twice = (data[method+k] for k in VARIANTS)
        require(-HALF <= x <= HALF and (tag == "ok" or x == 0), "proposal or fallback "+method)
        require((projected, once, twice) == (between(x, left, right), between(x, 0, target),
                                             between(x, 0, 2*target)), "wrong transform "+method)
        require(abs(d-projected) <= abs(d-x), "projection loss")
        require(abs(d-once) <= abs(d) and abs(d-twice) <= abs(d), "unsafe clipped step")
    require("flat" not in statuses or set(statuses) == {"flat"}, "partial flat dispatch")
    require(level != "flat" or set(statuses) == {"flat"}, "flat dispatch")
    return data


def population(stream, count):
    require(type(count) is int and 1 <= count <= 64, "groups")
    parsed = csv.reader(stream, strict=True)
    require(tuple(next(parsed, ())) == HEADER, "fields")
    unique = {f"{k:04d}" for k in range(1, 144*count+1)}
    flat = {}
    rows = []
    for g, c, m in product(range(count), range(72), (4, 8)):
        fields = next(parsed, ())
        label = f"row {len(rows)+1} ({g},{c},{m}): "
        require(len(fields) == len(HEADER) and fields[0] in unique, label+"missing or duplicate key")
        unique.remove(fields[0])
        try:
            row = validate(dict(zip(HEADER, fields, strict=True)), g, c, m)
        except ValueError as exc:
            raise ValueError(label+str(exc)) from exc
        if row["level"] == "flat":
            key = g, m, row["noise"]
            require(flat.setdefault(key, fields[7:]) == fields[7:], label+"flat outputs differ")
        rows.append(row)
    require(not unique and next(parsed, None) is None, "wrong request count")
    return rows


def decision(directions, width, error, advantages, savings):
    """All values except directions are unaveraged sums in units of 2^-1074."""
    require(len(advantages) == 3 and len(savings) == 5, "comparison count")
    return (directions >= 18 and width*8 <= 24*U and error*128 < 24*11*U,
            all(1000*x >= 24*U for x in advantages),
            all(1000*x >= 24*U for x in savings))


def group_score(index, batch):
    require(len(batch) == 24 and {(r["group"], r["m"], r["case"]) for r in batch}
            == {(index, 8, i) for i in range(1, 48, 2)}, "primary membership")
    den = 24*U
    require(sum(abs(r["d"]) for r in batch)*64 == den*11, "zero reference")
    widths = [sum(r[b+"_hi"]-r[b+"_lo"] for r in batch) for b in BOXES]
    errors = [sum(abs(r[k]-r["d"]) for r in batch) for k in ("near", "gs_fit_p", *TEST_AGAINST)]
    n = sum(int(r["joint_lo"] > 0 or r["joint_hi"] < 0) for r in batch)
    gaps = [v-widths[-1] for v in widths[:-1]]
    gains = [v-errors[1] for v in errors[2:]]
    outcomes = decision(n, widths[-1], errors[0], gaps, gains)
    units = [widths[-1], errors[0], errors[1], *gaps, *gains]
    report = [index, n, *map(int, outcomes), *(x/den for x in units)]
    margins = dict(directions=str(n-18), width=str(Fraction(1, 8)-Fraction(units[0], den)),
                   near_strict=str(Fraction(11, 128)-Fraction(units[1], den)),
                   min_width_gain=str(Fraction(min(gaps), den)-Fraction(1, 1000)),
                   min_fit_gain=str(Fraction(min(gains), den)-Fraction(1, 1000)))
    return dict(zip(VOTES, report, strict=True)), margins


def statistics(values):
    # Display contract rounds per item, then rounds a well-summed total before /n.
    # Compute both rounds via integer ratios. Neither feeds back into decisions.
    values.sort()
    n = len(values)
    lo, hi = values[(n-1)//2]/U, values[n//2]/U
    total = sum(lift(x/U) for x in values)
    return (total/U)/n, (lo+hi)/2, values[-1]/U


def chunk(rows):
    n = len(rows)
    sections, methods, states = {}, {}, {}
    for b in BOXES:
        left, right = b+"_lo", b+"_hi"
        mean, med, worst = statistics([r[right]-r[left] for r in rows])
        sections[b] = dict(mean=mean, median=med, max=worst,
                           directions=sum(r[left] > 0 or r[right] < 0 for r in rows),
                           whole=sum((r[left], r[right]) == (-HALF, HALF) for r in rows))
    for p in NAMES:
        errors = [abs(r[p]-r["d"]) for r in rows]
        worse = sum(x > abs(r["d"]) for x, r in zip(errors, rows, strict=True))
        mean, med, worst = statistics(errors)
        methods[p] = dict(mae=mean, median=med, max=worst, still=sum(r[p] == 0 for r in rows),
                          opposite=sum((r[p] < 0 < r["d"]) or (r[p] > 0 > r["d"]) for r in rows),
                          worse_than_zero=worse)
    for m in ALGORITHMS:
        states[m] = dict(Counter(r[m+"_status"] for r in rows))
        require(sum(states[m].values()) == n, "status total")
    return dict(n=n, zero_mae=sum(abs(r["d"]) for r in rows)/(n*U),
                intervals=sections, estimate=methods, status=states)


def safeguards(rows):
    result = {}
    for m in ALGORITHMS:
        for suffix in ("_p", "_s1", "_s2"):
            margin = [abs(r["d"]-(r[m] if suffix == "_p" else 0))-abs(r["d"]-r[m+suffix])
                      for r in rows]
            require(min(margin) >= 0, "failed guard")
            result[m+suffix] = dict(strict=sum(x > 0 for x in margin), tie=margin.count(0), worse=0)
    return result


def analyze(stream, count=64, *, formal=False):
    """Read a requests.csv text stream. formal=True requires the entire official size."""
    require(type(formal) is bool and (not formal or count == 64), "formal denominator")
    rows = population(stream, count)
    layers = defaultdict(list)
    main = defaultdict(list)
    for r in rows:
        prefix = f'{r["m"]}-{r["noise"]}-'
        layers[prefix+r["level"]].append(r)
        if r["level"] in TYPES[:4]:
            layers[prefix+"strong"].append(r)
            if prefix == "8-10-":
                main[r["group"]].append(r)
    layers["all"] = rows
    layers["primary"] = layers["8-10-strong"]
    require(len(layers) == 30 and len(main) == count, "strata")
    group_data = [group_score(g, main[g]) for g in range(count)]
    votes = [record for record, _ in group_data]
    totals = {name: sum(r[name] for r in votes) for name in ("H1", "H2", "H3")}
    overlap = []
    improved = 0
    for i in range(0, len(rows), 2):
        short, long = rows[i:i+2]
        width = min(short["joint_hi"], long["joint_hi"])-max(short["joint_lo"], long["joint_lo"])
        require(0 <= width <= long["joint_hi"]-long["joint_lo"], "nested intersections")
        improved += int(width < long["joint_hi"]-long["joint_lo"])
        overlap.append(width)
    summary = dict(dev=not formal, n=len(rows), groups=count, successful_hard_checks=len(rows),
                   votes=totals, passed=({k: v >= 48 for k, v in totals.items()} if formal else None),
                   strata={name: chunk(sample) for name, sample in layers.items()},
                   nested=dict(n=len(overlap), short_improves_long=improved,
                               combined_width=statistics(overlap)[0]))
    details = dict(margins=[margins for _, margins in group_data],
                   guards={tag: safeguards(layers[tag]) for tag in ("primary", "all")},
                   table_checks_only=True, dual_columns_verified=False)
    return summary, votes, details


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Check a public requests.csv on stdin, without a seed")
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--formal-layout", action="store_true",
                        help="apply 48/64 gate to a 64-group table, not proof of published provenance")
    args = parser.parse_args()
    table, records, guard = analyze(sys.stdin, count=args.groups, formal=args.formal_layout)
    print(json.dumps(dict(summary=table, votes=records, audit=guard),
                     allow_nan=False, sort_keys=True, separators=(",", ":")))
