"""Aggregate the development records. This script reads only this directory."""
import csv
from pathlib import Path
from statistics import fmean, median


def read(name):
    with Path(__file__).with_name(name+".csv").open(encoding="utf8", newline="") as f:
        return [{k: v if k in ("case", "method") else float(v) if v else None
                 for k, v in row.items()} for row in csv.DictReader(f)]


def avg(rows, key):
    return fmean(x[key] for x in rows)


def total(rows, key):
    return sum(x[key] for x in rows)


def show(label, *values):
    print(label, *("%.8g" % v for v in values))


def report():
    risk, timing, audit = map(read, ("risk", "timing", "sensor"))
    assert len(risk) == 96 and len(timing) == len(audit) == 16
    cases = list(dict.fromkeys(x["case"] for x in risk))
    methods = list(dict.fromkeys(x["method"] for x in risk))
    assert len(cases) == 8 and len(methods) == 6
    print("group, method, MAE, depth_abs, moved%, full_n, short_n, harmed_n, max_harm")
    for name in ["all", "strong", *cases]:
        for method in methods:
            rows = [x for x in risk if x["method"] == method and
                    (name == "all" or x["case"] == name or
                     name == "strong" and x["case"].startswith("strong_"))]
            assert len(rows) == {"all": 16, "strong": 8}.get(name, 2)
            show(name+" "+method, avg(rows, "mae_m"), avg(rows, "depth_abs_m"),
                 100*total(rows, "moved_n")/total(rows, "n"),
                 *(total(rows, k) for k in ("full_n", "short_n", "harmed_n")),
                 max(x["worst_m"] for x in rows))
    print("sensor: count, unit errors, misses, then mean widths in codes")
    show("boxes", *(total(audit, k) for k in ("boxes", "error_endpoint_n", "misses")),
         *(avg(audit, k) for k in ("coarse_codes", "tight_codes", "halo_near_codes", "center_codes")))
    print("geometry: count misses multi separated mean_hull")
    for method in ("loose", "single", "guard"):
        rows = [x for x in risk if x["method"] == method]
        show(method, *(total(rows, k) for k in ("n", "height_misses", "multi_n", "separated_n")),
             avg(rows, "hull_mean_m"))
    print("strong per seed: MAE moved count, test against loose and initial")
    for x in risk:
        if x["case"].startswith("strong_") and x["method"] == "guard":
            peers = [y for y in risk if y["method"] in ("initial", "loose") and
                     y["case"] == x["case"] and y["seed"] == x["seed"]]
            passed = x["moved_n"] >= 2 and all(x["mae_m"] < y["mae_m"] for y in peers)
            print(int(x["seed"]), x["case"], x["mae_m"], int(x["moved_n"]), passed)
    print("timing median max (ms)")
    for k in timing[0]:
        if k.endswith("_ms"):
            show(k, median(t[k] for t in timing), max(t[k] for t in timing))


if __name__ == "__main__":
    report()
