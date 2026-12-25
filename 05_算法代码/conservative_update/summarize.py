"""Reproduce the report from frozen tables without generating any scenes."""
import argparse
import csv
from pathlib import Path
from statistics import fmean, median


def read(split, kind):
    path = Path(__file__).resolve().with_name(split+"_"+kind+".csv")
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: v if k in ("block", "case", "method") else float(v) if v else None
                 for k, v in row.items()} for row in csv.DictReader(f)]


def avg(rows, key):
    return fmean(x[key] for x in rows)


def total(rows, key):
    return sum(x[key] for x in rows)


def line(label, *nums):
    print(label, *("%.9g" % x for x in nums))


def main(split):
    scores = read(split, "risk")
    audit = read(split, "audit")
    timing = read(split, "timing")
    why = read(split, "reasons")
    cases = list(dict.fromkeys(x["case"] for x in scores))
    methods = list(dict.fromkeys(x["method"] for x in scores))
    n = 45 if split == "new" else 15
    assert len(scores) == 8*n and len(audit) == len(timing) == len(why) == n
    keys = {(x["block"], x["case"]) for x in audit}
    assert len(keys) == n and len(cases) == 15 and len(methods) == 8
    data = {m: [x for x in scores if x["method"] == m] for m in methods}
    for rows in [*data.values(), timing, why]:
        assert len(rows) == n and {(x["block"], x["case"]) for x in rows} == keys
    assert data["never"] == [dict(x, method="never") for x in data["init"]]
    print(split, n, "scenes", int(total(audit, "n")), "cells")
    def pick(method, name):
        return [x for x in data[method] if x["case"] == name]
    print("macro update mae mse delta harm tail5 diff worst_pixel worst_scene_delta")
    for m, rows in data.items():
        line(m, *(avg(rows, k) for k in ("update", "mae_m", "mse_m2", "delta_mae_m",
                                       "harm", "tail5_m", "diff_mae_m")),
             max(x["worst_m"] for x in rows), max(x["delta_mae_m"] for x in rows))
    print("case init_mae, then delta for", *methods[2:])
    for name in cases:
        line(name, avg(pick("init", name), "mae_m"),
             *(avg(pick(m, name), "delta_mae_m") for m in methods[2:]))
    print("case method mae rim floor depth_bias depth_abs diff")
    for name in ("pit", "fine", "dark", "noise", "weak"):
        for m in methods:
            line(name+" "+m, *(avg(pick(m, name), key) for key in
                              ("mae_m", "rim_m", "floor_m", "depth_bias_m", "depth_abs_m", "diff_mae_m")))
    print("pooled movers count harmed pre_mae post_mae")
    for m, rows in data.items():
        k = int(total(rows, "moved_n"))
        if k:
            line(m, k, total(rows, "moved_harm_n"),
                 total(rows, "moved_init_sum_m")/k, total(rows, "moved_sum_m")/k)
    print("interval macro")
    for k in ("support", "veto", "interval", "contains", "outside_search", "full", "shrunk",
              "kept", "missed_step_m", "covered_step_m", "upper_m", "delta_mae_m"):
        line(k, avg(audit, k))
    print("case n veto unsupported empty spans_zero opposed moved both_endpoints missed harmed")
    for name in [*cases, "all"]:
        sel = [x for x in why if name in (x["case"], "all")]
        aud = [x for x in audit if name in (x["case"], "all")]
        line(name, *(total(sel, k) for k in ("n", "veto", "unsupported", "no_solution", "spans_zero",
                                             "one_sided_rejected", "moved", "entire_search")),
             total(aud, "missed_moved_n"), total(aud, "wrong_n"))
    print("timing median max total (ms)")
    for k in ("gs_ms", "inverse_ms", "band_ms", "restrict_ms", "extra_ms"):
        line(k, median(x[k] for x in timing), max(x[k] for x in timing), total(timing, k))
    line("sum_extra_over_gs", total(timing, "extra_ms")/total(timing, "gs_ms"))
    b = data["bounded"]
    checks = [avg(b, "mae_m") < avg(data[m], "mae_m") for m in ("init", "half")]
    checks += [avg(b, "tail5_m") < avg(data["gs"], "tail5_m")]
    checks += [avg(pick("bounded", "pit"), k) < avg(pick("init", "pit"), k)
               for k in ("mae_m", "depth_abs_m")]
    checks += [total(pick("bounded", name), "moved_n") == 0 for name in ("flat", "cross", "dark")]
    print("registered checks: mae_init mae_half tail_gs pit_mae pit_depth flat cross dark")
    print(checks, "all_pass", all(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "new"))
    main(parser.parse_args().split)
