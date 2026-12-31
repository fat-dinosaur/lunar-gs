"""Aggregate sufficient statistics. This script never imports the scene generator."""
import csv
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    with (HERE/(name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def query(table, **which):
    [row] = [r for r in table if all(r[k] == v for k, v in which.items())]
    return {k: float(v) for k, v in row.items() if k not in which}


def avg(t):
    return round(t["capped_mm"]/t["n"], 4) if t["n"] else "-"


def report():
    stats, edges, photo = load("points"), load("edges"), load("photo")
    impact, paired, controls = load("impact"), load("paired"), load("controls")
    arms = list(dict.fromkeys(t["arm"] for t in stats))
    cases = list(dict.fromkeys(t["case"] for t in photo))

    def point(a, label, c="TOTAL", stage="field"):
        return query(stats, case=c, arm=a, stage=stage, region=label)

    def edge(a, label, axis="x4"):
        return query(edges, case="TOTAL", arm=a, stage="field", axis=axis, region=label)

    print("arm H ans/H10center/H10/H50/cap/over100 O10/good10 fullcap HHx4/OOx4/HHy1/OOy1 HHbig/flat_flip/miss")
    for a in arms:
        p, e = point(a, "H"), edge(a, "H")
        print(a, int(p["ans"]), int(point(a, "H", stage="center")["mm10"]),
              int(p["mm10"]), int(p["mm50"]), avg(p), int(p["over100"]),
              int(point(a, "O")["mm10"]), int(point(a, "O_good")["mm10"]), avg(point(a, "all")),
              avg(e), avg(edge(a, "O")), avg(edge(a, "H", "y1")), avg(edge(a, "O", "y1")),
              int(e["big"]), int(e["flat_flip"]), int(e["lost"]))
    for a in ("row", "linear", "classic", "vab", "v2", "group", "pin", "group_no_old"):
        print("H10 by scene", a, *[int(point(a, "H", c)["mm10"]) for c in cases])
    for key in ("step", "jump", "border", "flat", "occluded", "repeat", "slope"):
        print(key, "n", int(point("classic", key)["n"]), "ans fail1px px05 cap x4")
        for a in ("vab", "patch", "iso", "seed", "clear", "v2", "v2wide", "v2small"):
            p = point(a, key)
            print(a, int(p["ans"]), int(p["n"]-p["px1"]), int(p["px05"]), avg(p),
                  avg(edge(a, key)) if key in ("step", "slope") else "-")
    for a in ("vab", "v2", "v2small", "v2wide"):
        row = query(impact, case="TOTAL", arm=a)
        print(a, "old damage and review", row)
    for t in paired:
        if t["case"] == "TOTAL":
            print("pair", t["method"], t["control"], *(t[k] for k in
                  ("different_domain", "changed", "gained", "lost")))
    for a in ("classic", "vab", "v2", "group", "pin", "group_sparse"):
        block = [p for p in photo if p["arm"] == a]
        n = sum(int(p["kernels"]) for p in block)
        means = []
        for eye in ("left", "right"):
            den = sum(int(p[eye+"_vs_classic"]) for p in block)
            for quantity in ("_vs_classic_sum", "_ref_sum"):
                means.append(round(sum(float(p[eye+quantity]) for p in block)/den, 6) if den else "-")
        print("joint photo", a, n, *means)
    for r in controls:
        if ((r["region"] == "patch" and r["arm"] == "nearest")
                or (r["region"] == "Q" and r["case"] == "S1" and r["arm"] == "ssd9")
                or (r["case"] == "S3" and ((r["arm"] == "ssd9" and r["region"].startswith("fin"))
                    or (r["arm"] == "ssd1" and r["region"].startswith("inner"))))):
            print("sanity", r["case"], r["arm"], r["region"], r["n"], r["px1"])


if __name__ == "__main__":
    report()
