"""Read-only display of fixed-weight score tables and registered checks."""
import csv
from pathlib import Path
from statistics import fmean, median


def load(stem):
    path = Path(__file__).resolve().with_name(stem+".csv")
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: v if k in ("method", "case", "split") else float(v) if v else None
                 for k, v in item.items()} for item in csv.DictReader(f)]


def avg(rows, key):
    return fmean(x[key] for x in rows)


def show(label, *args):
    print(label, *("%.8g" % x for x in args))


def main():
    rows = load("risk")
    times = load("timing")
    diag = load("diagnostics")
    methods = list(dict.fromkeys(x["method"] for x in rows))
    cases = list(dict.fromkeys(x["case"] for x in rows))
    assert len(rows) == 144 and len(times) == 16 and len(diag) == 18
    assert len(methods) == 8 and len(cases) == 9
    data = {(int(x["seed"]), x["case"], x["method"]): x for x in rows}
    assert len(data) == len(rows)
    for d in diag:
        peers = [x for x in rows if (x["seed"], x["case"]) == (d["seed"], d["case"])]
        assert len(peers) == len(methods)
        for x in peers:
            assert x["cells"] == d["cells"] and x["pairs"] == d["edges"]
            counts = [x["n_"+str(k)] for k in (20, 40, 60, 80, 100)]
            assert sum(counts) == x["pairs"]
            weighted = sum((x["length_"+str(k)+"_m"] or 0)*n
                           for n, k in zip(counts, (20, 40, 60, 80, 100)))
            assert abs(weighted/x["pairs"]-x["pair_mae_m"]) < 1.e-10
    print("fixed denominator:", int(sum(x["edges"] for x in diag)), "of", len(diag)*60,
          "pairs;", int(sum(x["cells"] for x in diag)), "prior cells")

    def subset(group, name):
        return [x for x in rows if (group == "all" or x["case"] == group or
                                   (group == "identifiable" and x["case"] in ("peak", "light")))
                and x["method"] == name]

    def increase(x, key="pair_mae_m"):
        return x[key]-data[int(x["seed"]), x["case"], "prior"][key]

    for group in ("all", "identifiable"):
        print(group, "pair_mae delta height_mae peak moved% mean_abs_step worst_scene_delta")
        for name in methods:
            pool = subset(group, name)
            worst = max(pool, key=increase)
            show(name, avg(pool, "pair_mae_m"), fmean(map(increase, pool)),
                 avg(pool, "mae_m"), avg(pool, "peak_error_m"),
                 100*fmean(x["moved_n"]/x["cells"] for x in pool), avg(pool, "abs_step_m"),
                 increase(worst))
    for key in ("pair_mae_m", "peak_error_m"):
        print(key, *methods)
        for case in cases:
            show(case, *(avg(subset(case, name), key) for name in methods))
    print("distance MAE 20 40 60 80 100 m and worst case")
    for name in methods:
        pool = subset("all", name)
        worst = max(pool, key=increase)
        show(name+" "+str(int(worst["seed"]))+" "+worst["case"],
             *(avg(pool, "length_"+str(d)+"_m") for d in (20, 40, 60, 80, 100)))
    print("case prior_finite pairs support% eligible% nonzero% mean_limit_m")
    for case in cases:
        pool = [x for x in diag if x["case"] == case]
        show(case, sum(x["cells"] for x in pool), sum(x["edges"] for x in pool),
             *(100*fmean(x[k]/x["cells"] for x in pool)
               for k in ("support_n", "eligible_n", "nonzero_n")), avg(pool, "avg_limit_m"))
    print("timing: median max ms")
    for k in times[0]:
        if k.endswith("_ms"):
            show(k, median(x[k] for x in times), max(x[k] for x in times))
    ident = subset("identifiable", "p_gs")
    print("p_gs per identifiable scene: delta pair, delta peak versus prior")
    for x in ident:
        show(str(int(x["seed"]))+" "+x["case"], increase(x), increase(x, "peak_error_m"))
    tests = dict(null=all(x["moved_n"] == 0 for x in rows
                          if x["case"] in ("flat", "stripe") and x["method"] in ("p_gs", "p_inverse")),
                 speed=median(x["refine_ms"] for x in times) < 1000.,
                 all_four=all(increase(x) <= 0 and increase(x, "peak_error_m") <= 0 for x in ident),
                 peak_better=avg(ident, "peak_error_m") <
                             avg(subset("identifiable", "prior"), "peak_error_m"),
                 all_cases=avg(subset("all", "p_gs"), "pair_mae_m") <=
                           avg(subset("all", "prior"), "pair_mae_m"))
    for method in ("prior", "p_inverse", "traditional", "p_direct"):
        tests["beats_"+method] = avg(ident, "pair_mae_m") < avg(subset("identifiable", method),
                                                                "pair_mae_m")
    print("checks", tests, "all", all(tests.values()))


if __name__ == "__main__":
    main()
