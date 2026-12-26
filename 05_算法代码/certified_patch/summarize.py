"""Read-only aggregation. 'wrong' is never pooled with the supported experiments."""
import csv
from pathlib import Path
from statistics import fmean, median


def read(name):
    with Path(__file__).resolve().with_name(name).open(encoding="utf8", newline="") as f:
        return [{k: v if k in ("case", "method") else float(v) if v else None
                 for k, v in row.items()} for row in csv.DictReader(f)]


def show(label, *data):
    print(label, *("-" if value is None else "%.9g" % value for value in data))


def avg(rows, col):
    return fmean(r[col] for r in rows) if rows[0][col] is not None else None


def report():
    scores, timing = read("risk.csv"), read("timing.csv")
    methods = list(dict.fromkeys(x["method"] for x in scores))
    names = list(dict.fromkeys(x["case"] for x in scores))
    assert len(scores) == 171 and len(timing) == 24
    assert len({(x["case"], x["method"], x["seed"]) for x in scores}) == len(scores)
    valid = [x for x in timing if x["case"] != "wrong"]
    print("case method: MAE MSE depth_abs rim_abs floor_abs harmed worst moved% full short misses multi separates hull")
    for name in ["valid", *names]:
        for method in methods:
            rows = [x for x in scores if x["method"] == method and
                    (x["case"] == name or (name == "valid" and x["case"] != "wrong"))]
            if not rows:
                continue
            assert len(rows) == (21 if name == "valid" else 3)
            pits = [x for x in rows if x["depth_abs_m"] is not None]
            fields = ("full_n", "short_n", "misses", "multi", "separates")
            show(name+" "+method, avg(rows, "mae_m"), avg(rows, "mse_m2"),
                 *(avg(pits, c) if pits else None for c in ("depth_abs_m", "rim_abs_m", "floor_abs_m")),
                 sum(x["harm_n"] for x in rows), max(x["max_harm_m"] for x in rows),
                 100*avg(rows, "moved_n")/1089,
                 *(sum(x[c] for x in rows) if rows[0][c] is not None else None for c in fields),
                 avg(rows, "mean_hull_m"))
    print("time: median, max (ms)")
    for col in ("gen_ms", "gs_ms", "single_scan_ms", "raw_ms", "link_ms",
                "clip_ms", "main_ms", "shift_scan_ms"):
        show(col, median(t[col] for t in valid), max(t[col] for t in valid))
    print("strong by seed: MAE depth_abs improved_n")
    strong = [x for x in scores if x["case"] == "strong"]
    init = [x for x in strong if x["method"] == "init"]
    tested = [x for x in strong if x["method"] == "linked"]
    for x in tested:
        show(str(int(x["seed"])), x["mae_m"], x["depth_abs_m"], x["improved_n"])
    checks = [all(x["improved_n"] >= 2 and x["mae_m"] < y["mae_m"]
                  and x["depth_abs_m"] < y["depth_abs_m"] and x["seed"] == y["seed"]
                  for x, y in zip(tested, init)),
              avg(tested, "moved_n")/1089 >= .05,
              avg(tested, "mae_m") <= .95*avg(init, "mae_m"),
              median(t["main_ms"] for t in valid) <= median(t["gs_ms"] for t in valid)]
    print("positive, coverage, MAE reduction, median time", checks, "all:", all(checks))


if __name__ == "__main__":
    report()
