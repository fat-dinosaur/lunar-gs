"""E030/R155. Deterministic standard-library recount from raw public CSVs only."""

import csv
import hashlib
import io
import json
import math
from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "replication/E030"
TABLES = DATA / "tables"
PROTOCOL = ROOT / "protocols/E030_实施.md"
BASE = ("geom", "endpoint", "profile", "cone", "native")
RULE = tuple(k + "_abs" for k in BASE) + ("cone_score", "native_score", "agree")
ALL = RULE + tuple("raw_" + k for k in BASE) + ("zero",)
PRIMARY, REF = "native_score", "profile_abs"
DEPTH = {"F": "0", "M": "0", "D05": "0.05", "D10": "0.10", "D20": "0.20", "D50": "0.50"}
FLAT, TARGET = ("F", "M"), ("D10", "D20")
LAW = ("lambert", "ls", "power", "mixture")
WORLD = tuple(DEPTH) + ("P",)
CAL, EVAL = range(160), range(160, 288)
GRID = 10**6


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def csv_data(blob):
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8"), newline=""))
    check(len(reader.fieldnames) == len(set(reader.fieldnames)), "duplicate column")
    rows = list(reader)
    check(all(None not in r and None not in r.values() for r in rows), "ragged")
    return rows


def read(name):
    return csv_data((TABLES / name).read_bytes())


def keys(rows):
    by_key = {}
    for row in rows:
        k = (int(row["group"]), int(row["slot"]))
        check(k not in by_key, ("duplicate", k))
        by_key[k] = row
    return by_key


def limits(d):
    # Convert each exact decimal endpoint separately, without 1.5 * float.
    return float(d / 2), float(3 * d / 2)


def combine(pred, truth):
    p, t = keys(pred), keys(truth)
    expected = {(g, s) for g in range(288) for s in range(16 if g in CAL else 56)}
    check(p.keys() == t.keys() == expected, "slot mismatch")
    groups = defaultdict(list)
    for k in sorted(expected):
        g, slot = k
        x, y = p[k], t[k]
        image = y["image"]
        check(image == x["image"] and len(image) == 64 and
              all(c in "0123456789abcdef" for c in image), ("image", k))
        w, turn, law = y["world"], int(y["turn"]), y["law"]
        d = Decimal(y["truth"])
        check(d.is_finite() and (Decimal("0.8") <= d <= Decimal("2.4") if w == "P"
                                else d == Decimal(DEPTH[w])), ("truth", k))
        raw = {m: float(x[m]) for m in BASE}
        scores = {m + "_abs": abs(v) for m, v in raw.items()}
        scores.update({m: float(x[m]) for m in ("native_score", "cone_score")})
        a, b = raw["native"], raw["cone"]
        scores["agree"] = min(abs(a), abs(b)) if (a > 0 and b > 0) or (a < 0 and b < 0) else 0.
        check(all(math.isfinite(v) and v >= 0 for v in scores.values()), ("score", k))
        for m in BASE:
            check(not x[m + "_error"] or (raw[m] == 0 and scores.get(m + "_score", 0) == 0),
                  ("failure not encoded as zero", k))
        low, high = limits(d)
        groups[g].append(dict(g=g, s=slot, law=law, turn=turn, w=w, image=image,
                              flat=w in FLAT, primary=w in TARGET, d=float(d),
                              lo=low, hi=high, raw=raw, scores=scores, pred=x))
    for g, rr in groups.items():
        required = set(product(LAW, (0, 1), FLAT if g in CAL else WORLD))
        check({(r["law"], r["turn"], r["w"]) for r in rr} == required, ("conditions", g))
        if g in EVAL:
            check(len({r["d"] for r in rr if r["w"] == "P"}) == 1, ("P varies", g))
    return groups


def load():
    return combine([r for i in (1, 2, 3) for r in read(f"predictions_0{i}.csv")],
                   read("truth_01.csv"))


def calibrate(groups):
    maxima = {g: {m: max(r["scores"][m] for r in groups[g]) for m in RULE} for g in CAL}
    ranks = {m: sorted(CAL, key=lambda g: -maxima[g][m]) for m in RULE}
    return maxima, ranks, {m: maxima[ranks[m][1]][m] for m in RULE}


def vote(r, m, q):
    if m == "zero":
        raw, score, use = 0., None, False
    elif m.startswith("raw_"):
        raw = r["raw"][m[4:]]
        score, use = None, raw != 0
    else:
        key = "native" if m == "agree" else m.split("_")[0]
        raw, score = r["raw"][key], r["scores"][m]
        use = score > q
    z = raw if use else 0.
    return dict(g=r["g"], s=r["s"], w=r["w"], law=r["law"], turn=r["turn"],
                flat=r["flat"], primary=r["primary"], d=r["d"], raw=raw, score=score,
                use=use, z=z, ae=abs(z - r["d"]), lo=r["lo"], hi=r["hi"],
                ok=not r["flat"] and r["lo"] <= z <= r["hi"])


def metrics(rr):
    n = len(rr)
    count = lambda fn: sum(1 for r in rr if fn(r))
    return dict(n=n, groups=len({r["g"] for r in rr}), hit=count(lambda r: r["ok"]),
                trigger=count(lambda r: r["use"]),
                trigger_groups=len({r["g"] for r in rr if r["use"]}),
                negative=count(lambda r: r["z"] < 0), zero=count(lambda r: r["z"] == 0),
                over=count(lambda r: r["z"] > r["hi"]),
                below=count(lambda r: r["z"] < r["lo"]),
                mae_m=math.fsum(r["ae"] for r in rr) / n,
                median_ae_m=median(r["ae"] for r in rr),
                worst_ae_m=max(r["ae"] for r in rr))


def rollup(m, rr):
    flat = [r for r in rr if r["flat"]]
    tgt = [r for r in rr if r["primary"]]
    fs, ts = metrics(flat), metrics(tgt)
    return dict(method=m, **ts, flat_groups=fs["trigger_groups"], flat_rows=fs["trigger"],
                flat_mae_m=fs["mae_m"], flat_max_m=fs["worst_ae_m"],
                worst_all_m=max(r["ae"] for r in rr))


def evalue(diff, tick):
    # X_g = diff[g]/16. a = b/8. All five products have a common denominator.
    check(-GRID < tick <= GRID and len(diff) == 128 and
          all(isinstance(x, int) and -16 <= x <= 16 for x in diff), "domain")
    den = 128 * (GRID + tick)
    hist = Counter(diff)
    terms = (math.prod((den + b * (GRID * x - 16 * tick))**n for x, n in hist.items())
             for b in (1, 2, 4, 6, 8))
    return Fraction(sum(terms), 5 * den**128)


def lower(diff):
    a, b = -GRID, GRID + 1
    while b - a > 1:
        mid = (a + b) // 2
        if evalue(diff, mid) >= 40:
            a = mid
        else:
            b = mid
    return a


def paired(diff):
    wins, losses = sum(v > 0 for v in diff), sum(v < 0 for v in diff)
    n = wins + losses
    p = Fraction(sum(math.comb(n, k) for k in range(wins, n + 1)), 2**n)
    return dict(w=wins, t=len(diff) - n, l=losses, sign_exact=str(p),
                sign_p=float(p), sign_pass=40 * p <= 1, net=sum(diff))


def decision(diff, success, k, errors):
    result = paired(diff)
    tick = lower(diff)
    passed = result["sign_pass"] and 10 * sum(diff) >= 2048 and k <= 6 and errors == 0
    values = {str(j): float(evalue(diff, j)) for j in sorted({0, 100000, tick, tick+1})
              if -GRID < j <= GRID}
    return dict(**result, primary_hits=success, reference_hits=success-sum(diff),
                mean=sum(diff)/2048, gain_pass=10*sum(diff) >= 2048,
                flat_groups=k, errors=errors, pass_main=passed, absolute_75=success >= 1536,
                lower_tick=tick, e_at_tick=values, supports_gt_0=passed and tick >= 0,
                supports_gt_10pp=passed and tick >= 100000,
                diff_counts={str(k): n for k, n in sorted(Counter(diff).items())})


def status(rr):
    dist = lambda k: dict(Counter(r["pred"][k] for r in rr))
    return dict(n=len(rr), errors={k: sum(bool(r["pred"][k + "_error"]) for r in rr)
                                  for k in BASE},
                states={k: dist(k) for k in ("status", "converged", "winner", "flat0", "flat",
                                           "pos", "neg", "at_gain", "at_depth", "cone_edge")},
                evals=sum(int(r["pred"]["evals"]) for r in rr))


def image_audit(groups):
    by_image = defaultdict(list)
    for rows in groups.values():
        for r in rows:
            by_image[r["image"]].append(r)
    repeated = [rr for rr in by_image.values() if len(rr) > 1]
    return dict(unique=len(by_image), repeated=len(repeated),
                across_groups=sum(len({r["g"] for r in rr}) > 1 for rr in repeated),
                matched_flat_turn_pairs=sum(
                    len(rr) == 2 and rr[0]["flat"] and {r["turn"] for r in rr} == {0, 1}
                    and len({(r["law"], r["w"], r["g"]) for r in rr}) == 1
                    for rr in repeated),
                differing_native_depth=sum(len({r["raw"]["native"] for r in rr}) > 1
                                           for rr in repeated))


def stratify(m, rr):
    bins = defaultdict(list)
    for r in rr:
        for w, law, turn in product((r["w"], "flat" if r["flat"] else
                                    "target" if r["primary"] else "other"),
                                   ("all", r["law"]), ("all", str(r["turn"]))):
            bins[w, law, turn].append(r)
    return [dict(method=m, world=w, law=law, turn=turn, **metrics(v))
            for (w, law, turn), v in sorted(bins.items())]


def sensitivity(groups, ev, maxima, ranks):
    out = []
    for m in RULE:
        vals = [maxima[g][m] for g in ranks[m]]
        for j in range(3):
            q, g = vals[j], ranks[m][j]
            witness = next(x for x in groups[g] if x["scores"][m] == q)
            rr = [vote(r, m, q) for r in ev if r["primary"] or r["flat"]]
            tgt = [x for x in rr if x["primary"]]
            out.append(dict(method=m, rank=j+1, threshold=q, cal_group=g,
                            cal_slot=witness["s"], law=witness["law"], turn=witness["turn"],
                            world=witness["w"], tied_cal=vals.count(q),
                            tied_eval=sum(x["score"] == q for x in rr),
                            hit=sum(x["ok"] for x in tgt),
                            nominal=sum(x["ok"] and not x["turn"] for x in tgt),
                            rotated=sum(x["ok"] and x["turn"] for x in tgt),
                            flat_groups=len({x["g"] for x in rr if x["flat"] and x["use"]}),
                            flat_rows=sum(x["flat"] and x["use"] for x in rr),
                            cal_ge_015=sum(v >= 0.15 for v in vals) if m.endswith("_abs") else "",
                            cal_ge_030=sum(v >= 0.30 for v in vals) if m.endswith("_abs") else ""))
    return out


def edge_rows(votes, thresholds):
    rows = []

    def add(kind, m, x):
        rows.append(dict(kind=kind, method=m, group=x["g"], slot=x["s"], law=x["law"],
                         turn=x["turn"], world=x["w"], d_m=x["d"], score=x["score"],
                         threshold=thresholds[m], raw_m=x["raw"], output_m=x["z"],
                         hit=int(x["ok"]), abs_error_m=x["ae"]))

    for m in RULE:
        flat = [x for x in votes[m] if x["flat"]]
        target = [x for x in votes[m] if x["primary"]]
        for x in flat:
            if x["use"]:
                add("flat_trigger", m, x)
        add("largest_flat_score", m, max(flat, key=lambda x: x["score"]))
        add("worst_target", m, max(target, key=lambda x: x["ae"]))
        add("nearest_gate", m, min(target, key=lambda x: abs(x["score"] - thresholds[m])))
        if m == REF:
            for x in target:
                if x["use"]:
                    add("reference_trigger", m, x)
        if m in (PRIMARY, "cone_score"):
            for turn in (0, 1):
                for w in ("D05", "D10", "D20"):
                    block = [x for x in votes[m] if x["turn"] == turn and x["w"] == w]
                    for kind, pick, key in (
                        ("closest_lost_hit", [x for x in block if not x["use"]
                                              and x["lo"] <= x["raw"] <= x["hi"]],
                         lambda x: thresholds[m] - x["score"]),
                        ("worst_trigger", [x for x in block if x["use"]], lambda x: -x["ae"]),
                        ("closest_endpoint", [x for x in block if x["use"]],
                         lambda x: min(abs(x["z"]-x["lo"]), abs(x["z"]-x["hi"])))):
                        if pick:
                            add(kind, m, min(pick, key=key))
    return rows


def csv_out(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def reports():
    groups = load()
    cal = [r for g in CAL for r in groups[g]]
    ev = [r for g in EVAL for r in groups[g]]
    maxima, ranks, thresholds = calibrate(groups)
    costs = read("cost_01.csv")
    check(len(costs) == 288 and {int(r["group"]) for r in costs} == set(groups), "cost")
    votes = {m: [vote(r, m, thresholds.get(m)) for r in ev] for m in ALL}
    totals = [rollup(m, rr) for m, rr in votes.items()]
    cells = [x for m, rr in votes.items() for x in stratify(m, rr)]
    per_group = []
    counts = {}
    for m, rr in votes.items():
        bins = defaultdict(list)
        counts[m] = defaultdict(list)
        for x in rr:
            bins[x["g"]].append(x)
        for g in EVAL:
            block = bins[g]
            t = rollup(m, block)
            worst = max(block, key=lambda x: x["ae"])
            t.update(group=g, worst_slot=worst["s"])
            for turn in (0, 1):
                n = sum(x["primary"] and x["ok"] and x["turn"] == turn for x in block)
                t[f"hit_{turn}"] = n
                counts[m][str(turn)].append(n)
            counts[m]["both"].append(t["hit"])
            per_group.append(t)
    diff = lambda m, turn: [a-b for a, b in zip(counts[PRIMARY][turn], counts[m][turn], strict=True)]
    errors = sum(bool(r["pred"]["native_error"]) for r in cal + ev)
    k = next(t["flat_groups"] for t in totals if t["method"] == PRIMARY)
    main = decision(diff(REF, "both"), sum(counts[PRIMARY]["both"]), k, errors)
    raw_agree = {}
    for m in BASE:
        raw_agree[m] = sum(x["primary"] and x["ok"] and not y["ok"]
                           for x, y in zip(votes["raw_" + m], votes[PRIMARY], strict=True))
    costs_by_phase = {s: str(sum(Decimal(x["seconds"]) for x in costs if int(x["group"]) in ids))
                      for s, ids in (("cal", CAL), ("eval", EVAL))}
    paired_counts = {}
    for m in ALL:
        paired_counts[m] = {}
        for t in ("both", "0", "1"):
            a = paired(diff(m, t))
            paired_counts[m][t] = {key: a[key] for key in ("w", "t", "l", "net")}
    locked = dict(protocol_sha256=digest(PROTOCOL.read_bytes()),
                  inputs={n: digest((TABLES / n).read_bytes()) for n in
                          ["predictions_01.csv", "predictions_02.csv", "predictions_03.csv",
                           "truth_01.csv", "cost_01.csv"]},
                  status_cal=status(cal), status_eval=status(ev), images=image_audit(groups),
                  seconds_by_phase=costs_by_phase, thresholds=thresholds, main=main,
                  native_minus_each=paired_counts, raw_only_vs_native=raw_agree,
                  primary_native_status={tag: status([r for r, x in zip(ev, votes[PRIMARY], strict=True)
                                                      if x["primary"] and x["ok"] == ok])
                                         for tag, ok in (("hit", True), ("miss", False))})
    return {"locked.json": json.dumps(locked, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            "totals.csv": csv_out(totals), "groups.csv": csv_out(per_group),
            "cells.csv": csv_out(cells), "diagnostics.csv": csv_out(sensitivity(groups, ev, maxima, ranks)),
            "edges.csv": csv_out(edge_rows(votes, thresholds))}


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--create", action="store_true")
    args = ap.parse_args()
    output = reports()
    if args.create and any((HERE / n).exists() for n in output):
        ap.error("no overwrites")
    for n, text in output.items():
        if args.create:
            with (HERE / n).open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        check((HERE / n).read_text(encoding="utf-8") == text, n)
        print(n, len(text.splitlines()), digest(text.encode()))


if __name__ == "__main__":
    main()
