"""Recount every retained A development example. No generator or estimator imports."""
from collections import Counter
import csv
from itertools import product
import json
from math import sqrt, isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
TEXT = {"world", "status", "branches", "flat", "initial_flat"}
KEY = ("group", "law", "rotate", "noise", "world")


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def read():
    with (HERE/"development.csv").open(encoding="utf-8", newline="") as f:
        rows = [{k: (v if k in TEXT else None if v == "" else float(v)) for k,v in row.items()}
                for row in csv.DictReader(f)]
    keys = set(product(range(8), (0., .37, 1.), (0, 1), (0., .002), "PMF"))
    keys.update(product(range(8), (.37,), (0, 1), (0., .002), ("shallow",)))
    check(len(rows) == len(keys) and {tuple(row[k] for k in KEY) for row in rows} == keys,
          "full factorial")
    for r in rows:
        check(all(isfinite(x) for x in r.values() if isinstance(x, float)), "finite")
        check((r["truth"] > 0.) == (r["world"] in ("P", "shallow")), "target")
        if r["world"] == "shallow":
            check(r["truth"] == .1, "shallow")
        for field in ("depth", "known_m", "endpoint_m"):
            check(-3. <= r[field] <= 3., "bounds")
        check(r["sse"] <= r["loss"] <= r["flat_loss"] and r["flat_sse"] <= r["flat_loss"],
              "objectives")
        support = min(r["flat_sse"]-r["sse"], r["flat_loss"]-r["loss"])
        check(isclose(r["score"], sqrt(max(0., support)/3200), abs_tol=1.e-14), "score")
        check((r["k_hat"] is None) == (r["depth"] == 0.), "null")
        check(r["k_hat"] is None or 0. <= r["k_hat"] <= 1., "law")
        check(r["normal"] < 2.e-10, "linear solve")
        winner = r["flat"] in ("stationary", "roundoff") and r["status"] in ("stationary", "flat")
        check(r["winner"] == winner and
              r["all_ok"] == (winner and r["branches"] in ("", "stationary,stationary")),
              "status")
    return rows


def err(r, key="depth"):
    return 1000.*abs(r[key]-r["truth"])


def brief(rows):
    return dict(n=len(rows), zero_mm=mean(1000.*abs(r["truth"]) for r in rows),
                unknown_mm=mean(err(r) for r in rows),
                endpoint_mm=mean(err(r, "endpoint_m") for r in rows),
                known_mm=mean(err(r, "known_m") for r in rows),
                max_mm=max(err(r) for r in rows),
                median_score=median(r["score"] for r in rows),
                score_zero=sum(r["score"] == 0. for r in rows),
                winner_fail=sum(not r["winner"] for r in rows),
                any_fail=sum(not r["all_ok"] for r in rows))


def key_info(r):
    return {k: r[k] for k in KEY+("truth", "depth", "score", "k_hat", "status", "branches",
                                 "known_m", "endpoint_m")}


def details(rows):
    val = brief(rows)
    val["worst"] = key_info(max(rows, key=err))
    val["score_range"] = [min(r["score"] for r in rows), max(r["score"] for r in rows)]
    val["max_support"] = key_info(max(rows, key=lambda r:r["score"]))
    val["min_support"] = key_info(min(rows, key=lambda r:r["score"]))
    val["negative"] = sum(r["depth"] < 0 for r in rows)
    val["flat_pick"] = sum(r["depth"] == 0 for r in rows)
    val["zero_score_nonzero_depth"] = sum(r["score"] == 0. and r["depth"] != 0. for r in rows)
    val["endpoint_better"] = sum(err(r, "endpoint_m") < err(r)-1.e-6 for r in rows)
    val["unknown_better"] = sum(err(r) < err(r, "endpoint_m")-1.e-6 for r in rows)
    ks = [abs(r["k_hat"]-r["law"]) for r in rows if r["truth"] > 0. and r["k_hat"] is not None]
    val.update(k_n=len(ks), k_mae=mean(ks) if ks else None)
    val["strata"] = {k+"="+str(v): brief([r for r in rows if r[k] == v])
                     for k in ("rotate", "noise") for v in sorted({r[k] for r in rows})}
    val["group_mm"] = [mean(err(r) for r in rows if r["group"] == g) for g in range(8)]
    return val


def summary(rows):
    s = {}
    for ctl, laws in (("endpoints", (0., 1.)), ("interior", (.37,))):
        sample = [r for r in rows if r["law"] in laws]
        s[ctl] = {w: details([r for r in sample if r["world"] == w])
                  for w in sorted({r["world"] for r in sample})}
    s["ranking"] = {}
    for label in ("P", "shallow"):
        pit = [r for r in rows if r["world"] == label]
        gap = [r["score"]-max(t["score"] for t in rows if t["world"] in ("M","F") and
                              all(t[k] == r[k] for k in KEY[:-1])) for r in pit]
        s["ranking"][label] = dict(n=len(pit), above_both=sum(g>0. for g in gap),
                                    tied_max=sum(g==0. for g in gap), min_margin=min(gap))
    # Descriptive post-run overlap only. Not an operating threshold or a gate.
    flat = [r["score"] for r in rows if r["world"] in ("M", "F")]
    shallow = [r["score"] for r in rows if r["world"] == "shallow"]
    s["overlap"] = dict(flat_n=len(flat), shallow_n=len(shallow),
                        flat_at_or_above_shallow_min=sum(a >= min(shallow) for a in flat),
                        shallow_at_or_below_flat_max=sum(a <= max(flat) for a in shallow),
                        max_flat=max(flat), min_shallow=min(shallow))
    # Continuous objective need not beat endpoint fits when local optimization stalls.
    diff = [r["loss"]-r["endpoint_loss"] for r in rows]
    s["quality"] = dict(n=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
                        branch_statuses=dict(Counter(r["branches"] for r in rows)),
                        flat_statuses=dict(Counter(r["flat"] for r in rows)),
                        failed={k:sum(not r[k] for r in rows)
                                for k in ("all_ok", "winner", "endpoint_ok", "known_ok",
                                          "lambert_ok", "ls_ok")},
                        max_negative=max(r["negative"] for r in rows),
                        max_normal=max(r["normal"] for r in rows),
                        at_bounds=sum(bool(r["edge"] or r["gain_edge"]) for r in rows),
                        above_endpoint_1e8=sum(x > 1.e-8 for x in diff),
                        max_over_endpoint=max(diff), worst_over_endpoint=key_info(rows[diff.index(max(diff))]),
                        mean_evals=mean(r["evals"] for r in rows),
                        max_evals=max(r["evals"] for r in rows))
    return s


if __name__ == "__main__":
    out = summary(read())
    time = json.loads((HERE/"cost.json").read_text(encoding="utf-8"))
    secs = sorted(time["methods_s"])
    check(len(secs) == 320 and min(secs) > 0., "times")
    print("mean/median/P95/max s", mean(secs), median(secs), secs[303], secs[-1])
    print("quality", out["quality"])
    print("ranking", out["ranking"])
    for k in ("endpoints", "interior"):
        for w, row in out[k].items():
            print(k, w, row["n"], *(round(row[t+"_mm"], 4)
                  for t in ("unknown", "endpoint", "known", "max")), "zero", row["score_zero"])
    dest = HERE/"summary.json"
    if sys.argv[1:] == ["--record"]:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write("\n")
    check(json.loads(dest.read_text(encoding="utf-8")) == out, "summary changed")
