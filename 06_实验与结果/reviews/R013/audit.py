"""Read a specified E006 trials file only on explicit request. No result discovery.

Pass 1: reconstruct from rounded e fields without loading the author summary.
Pass 2: compare a saved independent report with a separately supplied summary.
No project imports or execution. This module never writes files.
"""
import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction as Q
from hashlib import sha256
from io import StringIO
from itertools import combinations, product
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from inference import LIMITS, TERMS, bootstrap, describe, holm

REV = "4d7a70fcc1243fe4abd35f742788761c4ac80879"
CONFIG_DIGEST = "536399d38c29f9498ca9b0c4400fdc35779bb0ec6dba1fc816ba76e189380adc"
METHODS = ("robust", "init_mean", "pyramid", "anchor", "uniform", "slope_half",
           "unbalanced", "curvature")
CELLS = tuple(product((4, 16), (8, 12), ("fixed", "changed")))
WORLDS = "PMF"
HEADER = ("case", "seed", "half_angle_deg", "diameter_m", "light", "method", "ref_P", "ref_M",
          *(field+"_"+w for w in WORLDS for field in ("n", "edge", "e", "mae")), "status", "R")
# A bound on absolute binary64 arithmetic error for this small, bounded reduction.
# Only marks review cases. It is never added to a decision threshold.
FP = Q(1, 10**12)


def check(value, reason):
    if not value:
        raise ValueError(reason)


def roster(split):
    check(split in ("development", "evaluation"), "explicit role needed")
    raw = subprocess.check_output(["git", "show", REV+":06_实验与结果/protocols/E006.json"],
                                  cwd=Path(__file__).resolve().parent)
    check(sha256(raw).hexdigest() == CONFIG_DIGEST, "unexpected protocol bytes")
    cfg = json.loads(raw)
    dev = cfg["roles"]["development"]
    labels = cfg["roles"]["evaluation"]
    expected = np.random.Generator(np.random.PCG64(601207)).integers(10**7, 10**8, 128)
    check(dev == ["texture-3", "texture-9"] and labels == [f"texture-{s}" for s in expected]
          and len(set(labels+dev)) == 130, "unexpected seed plan")
    return tuple(sorted(int(t.split("-")[1]) for t in cfg["roles"][split]))


def number(s):
    # Only accept canonical records.write_csv .12g output.
    check(isinstance(s, str) and 0 < len(s) <= 32, "empty or oversized value")
    x = float(s)
    check(math.isfinite(x) and abs(x) <= 100 and format(x, ".12g") == s,
          f"nonfinite, out-of-envelope or noncanonical value {s!r}")
    return Q(s)


def radius(x):
    """Conservative half output unit of the 12-significant-digit format."""
    if x == 0:
        return Q(0)
    d = Decimal(x.numerator)/Decimal(x.denominator)
    return Q(5)*Q(10)**(d.copy_abs().adjusted()-12)


def metrics(e):
    # All unordered distances on (0,P,M,F) in order P,M,F,PM,PF,MF.
    points = (Q(0), *e)
    values = tuple(abs(x-y) for x, y in combinations(points, 2))
    check(len(values) == 6 and max(values) == max(points)-min(points), "range invariant")
    return values


@dataclass(frozen=True)
class Cell:
    name: str
    errors: tuple
    maes: tuple
    valid: tuple
    edges: tuple
    parts: tuple | None
    risk: Q | None
    exported: Q | None
    bound: Q

    @property
    def capped(self):
        return Q(2) if self.risk is None else min(Q(2), self.risk)


def atom(row, ref):
    valid, edges, errors, maes = [], [], [], []
    missing = ""
    for i, w in enumerate(WORLDS):
        n, k = row["n_"+w], row["edge_"+w]
        check(n == str(int(n)) and k == str(int(k)) and 0 <= int(k) <= int(n) <= 2304,
              "invalid pixel count")
        valid.append(int(n))
        edges.append(int(k))
        e, mae = row["e_"+w], row["mae_"+w]
        if int(n) != 2304:
            check(e == mae == "", "partial support must not carry a measurement")
            missing += w
            errors.append(None)
            maes.append(None)
            continue
        e, mae = number(e), number(mae)
        t = ref[min(i, 1)]  # D_F = D_M by construction
        check(abs(e+t) <= 6+radius(e)+radius(t)+FP and mae >= 0, "impossible D or MAE")
        errors.append(e)
        maes.append(mae)
    check(row["status"] == (missing or "ok"), "inconsistent status")
    common = (row["case"], tuple(errors), tuple(maes), tuple(valid), tuple(edges))
    if missing:
        check(row["R"] == "", "partial cell cannot have R")
        return Cell(*common, None, None, None, Q(0))
    parts = metrics(errors)
    risk = max(parts)
    exported = number(row["R"])
    # One distance involves at most two independently rounded errors.
    bound = sum(sorted(map(radius, errors))[-2:])+FP
    check(exported >= 0 and abs(exported-risk) <= bound+radius(exported), "inconsistent R")
    return Cell(*common, parts, risk, exported, bound)


def parse(raw, seeds):
    reader = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    check(tuple(next(reader, [])) == HEADER, "wrong or duplicate column names")
    table, refs = {}, {}
    expected = set(product(seeds, CELLS, METHODS))
    for line, fields in enumerate(reader, 2):
        try:
            row = dict(zip(HEADER, fields, strict=True))
            keys = ("seed", "half_angle_deg", "diameter_m")
            s, a, d = (int(row[k]) for k in keys)
            light, method = row["light"], row["method"]
            key = (s, (a, d, light), method)
            check(key in expected and key not in table, "duplicate or unplanned key")
            check(all(str(int(row[k])) == row[k] for k in keys) and
                  row["case"] == f"s{s}_a{a}_{d}_{light[0]}_{method}", "key/name mismatch")
            ref = (number(row["ref_P"]), number(row["ref_M"]))
            check(ref == refs.setdefault((s, d), ref), "reference changed across conditions")
            check(ref[0] > ref[1] and max(map(abs, ref)) <= 10, "bad reference order or range")
            table[key] = atom(row, ref)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"line {line}: {error}") from error
    check(set(table) == expected, f"missing {len(expected-set(table))} planned rows")
    return table


def block(base, new, limit):
    """Calculate candidate minus baseline. Positive margins pass; equality passes."""
    check(len(base) == len(new) == 8, "unpaired block")
    capped = sum(c.capped-b.capped for b, c in zip(base, new))/8
    missing = [v.name for group in (base, new) for v in group if v.risk is None]
    if missing:
        return dict(capped=float(capped), complete=False, win=False, low=False, high=False,
                    missing=missing, review=False)
    delta = [c.risk-b.risk for b, c in zip(base, new)]
    changes = [[y-x for x, y in zip(b.parts, c.parts)] for b, c in zip(base, new)]
    means = [sum(row)/8 for row in zip(*changes)]
    margins = [-sum(delta)/8-limit, *(Q(1, 40)-v for v in means), Q(1, 4)-max(delta)]
    eps = max(b.bound+c.bound for b, c in zip(base, new))+FP
    names = ("gain", *TERMS, "cell")
    near = [k for k, v in zip(names, margins) if abs(v) <= eps]
    # Diagnostic replay on the printed R and printed e, never the primary computation.
    def binary(cell):
        p, m, f = map(float, cell.errors)
        return np.abs([p, m, f, p-m, p-f, m-f])
    diff = [float(c.exported)-float(b.exported) for b, c in zip(base, new)]
    shifts = np.mean([binary(c)-binary(b) for b, c in zip(base, new)], axis=0)
    replay = [np.mean(diff) <= -float(limit), *(shifts <= .025), max(diff) <= .25]
    flips = [k for k, v, flag in zip(names, margins, replay) if bool(flag) != (v >= 0)]
    check(set(flips) <= set(near), "float disagreement outside precision envelope")
    return dict(capped=float(capped), complete=True, delta=float(sum(delta)/8),
                parts=list(map(float, means)), changes_m=list(map(float, delta)),
                max_single_increase_m=float(max(map(max, changes))),
                gain=margins[0] >= 0, protected=min(margins[1:-1]) >= 0, cell=margins[-1] >= 0,
                win=min(margins) >= 0, low=min(margins) >= eps, high=min(margins) >= -eps,
                margin_m=dict(zip(names, map(float, margins))), precision_m=float(eps),
                review=bool(near), near=near, float_flips=flips, float_win=all(replay))

def cell_summary(group):
    ok = [c for c in group if c.risk is not None]
    result = dict(planned=len(group), complete=len(ok), R=describe(float(c.risk) for c in ok),
                  over_1m=sum(c.risk > 1 for c in ok),
                  capped_R=describe(float(c.capped) for c in group))
    for i, w in enumerate(WORLDS):
        result["signed_"+w] = describe(float(c.errors[i]) for c in group if c.errors[i] is not None)
        result["grid_"+w] = describe(float(c.maes[i]) for c in group if c.maes[i] is not None)
        result["finite_"+w] = sum(c.valid[i] for c in group)
        result["endpoint_"+w] = sum(c.edges[i] for c in group)
    result["absolute"] = {k: describe(float(c.parts[i]) for c in ok)
                          for i, k in enumerate(TERMS)}
    return result


def rebuild(raw, split):
    seeds = roster(split)
    table = parse(raw, seeds)
    methods = {m: cell_summary([table[s, c, m] for s in seeds for c in CELLS]) for m in METHODS}
    strata = {"a%d_d%d_%s" % c: {m: cell_summary([table[s, c, m] for s in seeds])
                                 for m in METHODS} for c in CELLS}
    ledgers, family, ranges = {}, {}, {}
    for ctrl, threshold in LIMITS.items():
        records = {}
        for s in seeds:
            records[str(s)] = block([table[s, c, ctrl] for c in CELLS],
                                    [table[s, c, "curvature"] for c in CELLS], threshold)
        ledgers[ctrl] = records
        complete = [r for r in records.values() if r["complete"]]
        family[ctrl] = dict(
            planned=len(seeds), complete=len(complete), wins=sum(x["win"] for x in complete),
            incomplete=[int(s) for s, x in records.items() if not x["complete"]],
            pass_gain=sum(x["gain"] for x in complete),
            pass_components=sum(x["protected"] for x in complete),
            pass_cell=sum(x["cell"] for x in complete),
            R_change_m=bootstrap([x["delta"] for x in complete]),
            capped_change_m=bootstrap([x["capped"] for x in records.values()]),
            components={t: describe(x["parts"][i] for x in complete) for i, t in enumerate(TERMS)})
        ranges[ctrl] = dict(low=sum(x["low"] for x in complete),
                            high=sum(x["high"] for x in complete),
                            replay=sum(x["float_win"] for x in complete),
                            near=[s for s, r in records.items() if r["review"]])
    decision = holm({k: v["wins"] for k, v in family.items()}, len(seeds))
    for key in family:
        family[key].update(decision[key])
    for side in ("low", "high"):
        scenario = holm({k: v[side] for k, v in ranges.items()}, len(seeds))
        for key, row in scenario.items():
            ranges[key]["passed_at_"+side] = row["passed"]
    near_one = sorted(c.name for c in table.values() if c.risk is not None and abs(c.risk-1) <= c.bound)
    summary = dict(split=split, n_blocks=len(seeds), n_inputs=len(seeds)*24, n_rows=len(table),
                   methods=methods, strata=strata, comparisons=family,
                   passed_all=all(v["passed"] for v in family.values()))
    return dict(revision=REV, csv_sha256=sha256(raw).hexdigest(), numpy=np.__version__,
                needs_precision=bool(near_one or any(v["near"] for v in ranges.values())),
                near_one_m=near_one, bounds=ranges, summary=summary, blocks=ledgers)


def compare(expected, observed):
    """Check every key; probabilities never get an absolute tolerance."""
    differences = []

    def walk(x, y, path):
        if type(x) is dict and type(y) is dict:
            for key in sorted(set(x) ^ set(y)):
                differences.append(path+"/"+key+" key")
            for key in sorted(set(x) & set(y)):
                walk(x[key], y[key], path+"/"+key)
        elif type(x) is list and type(y) is list and len(x) == len(y):
            for i, (a, b) in enumerate(zip(x, y)):
                walk(a, b, path+"/"+str(i))
        elif type(x) is float and type(y) in (float, int):
            prob = path.rsplit("/", 1)[-1] in ("p", "adjusted_p")
            if not math.isfinite(y) or not math.isclose(
                    x, y, rel_tol=2e-12 if prob else 0., abs_tol=0. if prob else 5e-10):
                differences.append(f"{path} ours={x} theirs={y}")
        elif type(x) is not type(y) or x != y:
            differences.append(f"{path} ours={x!r} theirs={y!r}")

    walk(expected, observed, "summary")
    return differences


def read_strict(path):
    def unique(pairs):
        out = dict(pairs)
        check(len(out) == len(pairs), "duplicate JSON key")
        return out
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    first = modes.add_parser("rebuild", help="explicit CSV input, no summary")
    first.add_argument("--split", choices=["development", "evaluation"], required=True)
    first.add_argument("--trials", type=Path, required=True)
    second = modes.add_parser("compare", help="compare the saved independent result afterward")
    second.add_argument("--report", type=Path, required=True)
    second.add_argument("--summary", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.mode == "rebuild":
        result = rebuild(args.trials.read_bytes(), args.split)
        code = 2 if result["needs_precision"] else 0
    else:
        report = read_strict(args.report)
        check(report["revision"] == REV, "wrong review version")
        differences = compare(report["summary"], read_strict(args.summary))
        result = dict(csv_sha256=report["csv_sha256"], differences=differences,
                      needs_precision=report["needs_precision"])
        code = 1 if differences else (2 if result["needs_precision"] else 0)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(run())
