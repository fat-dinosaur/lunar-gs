"""Balanced paired statistics. This module reads only this pilot's own tables."""
import argparse
import csv
import io
import itertools
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/"plan.json").read_bytes())
METHODS = PLAN["methods"]
READ = ["equal", "s25", "s100"]


def load(split, stem):
    with (HERE/(split+"_"+stem+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def table(records):
    f = io.StringIO()
    w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
    w.writeheader()
    for r in records:
        w.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    return f.getvalue().encode()


def grouped(families):
    yield "all", families
    for field in (0, 1, 2):
        for value in sorted({r[field] for r in families}):
            yield str(value), [r for r in families if r[field] == value]
    for shape, phase in sorted({r[1:] for r in families}):
        yield shape+"-"+phase, [r for r in families if r[1:] == (shape, phase)]


def checked(split):
    sc = PLAN["scenes"]
    families = list(itertools.product(map(str, sc[split]), sc["shape"], sc["phase"]))
    def key(f, rough):
        return "-".join((f[0], rough, f[1], f[2]))
    cases = {key(f, r) for f in families for r in sc["roughness"]}
    starts = load(split, "cases")
    clock = load(split, "clock")
    scores = load(split, "scores")
    initial = {r["case"]: r for r in starts}
    times = {(r["case"], r["material"], r["method"]): r for r in clock}
    data = {(r["case"], r["material"], r["method"], r["read"]): r for r in scores}
    arms = set(itertools.product(cases, PLAN["material"], METHODS))
    assert set(initial) == cases and len(starts) == len(cases)
    assert set(times) == arms and len(times) == len(clock)
    assert set(data) == {(*k, read) for k in arms for read in READ} and len(data) == len(scores)
    for name in cases:
        group = [r for r in clock if r["case"] == name]
        limit = min(int(r["total_ns"]) for r in group)
        assert {int(r["budget_ns"]) for r in group} == {limit}
        assert {int(r["order"]) for r in group} == set(range(len(group)))
    for arm, t in times.items():
        n = int(t["selected"])
        assert 0 <= n <= 100 and int(t["completed_ns"]) <= int(t["budget_ns"])
        assert n == 100 and not int(t["next_ns"]) or n < 100 and int(t["next_ns"]) > int(t["budget_ns"])
        for read, expected in zip(READ, [n, 25, 100]):
            r = data[(*arm, read)]
            assert int(r["step"]) == expected
            if read == "equal" and n in (25, 100):
                assert data[(*arm, "s"+str(n))]["sha256"] == r["sha256"]
    return families, initial, data, clock, key


def aggregate(split):
    families, starts, index, clocks, key = checked(split)
    stats, effect, costs = [], [], []
    for method in METHODS:
        ts = [r for r in clocks if r["method"] == method]
        ns = [int(r["selected"]) for r in ts]
        costs.append(dict(method=method, n=len(ns), steps_min=min(ns), steps_median=median(ns),
                          steps_max=max(ns), zero=ns.count(0),
                          wall100_ms=median(int(r["total_ns"]) for r in ts)/1e6,
                          cpu100_ms=median(int(r["process_ns"]) for r in ts)/1e6,
                          equal_ms=median(int(r["completed_ns"]) for r in ts)/1e6,
                          unused_max_ms=max(int(r["budget_ns"])-int(r["completed_ns"]) for r in ts)/1e6))
    for read, mat in itertools.product(READ, PLAN["material"]):
        def score(f, r, method):
            return index[key(f, r), mat, method, read]

        def gain(f, r, method):
            return 1000*(float(score(f, r, "pull")["mae_m"])-float(score(f, r, method)["mae_m"]))

        for method, rough in itertools.product(METHODS, ("smooth", "rough")):
            rows = [score(f, rough, method) for f in families]
            vals = [gain(f, rough, method) for f in families]
            def avg(metric, shape=None):
                return mean(float(r[metric]) for r in rows if shape is None or r["shape"] == shape)
            init_mae = mean(float(starts[r["case"]]["mae_m"]) for r in rows)
            stats.append(dict(read=read, material=mat, method=method, rough=rough, n=len(rows),
                mae_mm=1000*avg("mae_m"), initial_mm=1000*init_mae, gain_pull_mm=mean(vals),
                wins=sum(v > 0 for v in vals), losses=sum(v < 0 for v in vals), worst_gain_mm=min(vals),
                gradient_rms=avg("grad_rms"), highpass_mm=1000*avg("hp_rms_m"),
                true_depth_bias_mm=1000*avg("depth_error_m", "real"),
                true_abs_depth_mm=1000*avg("abs_depth_error_m", "real"),
                paint_depth_bias_mm=1000*avg("depth_error_m", "paint"),
                paint_excess_mm=1000*avg("excess_pit_m", "paint")))
        for label, sub in grouped(families):
            r = dict(read=read, material=mat, group=label, paired_conditions=len(sub),
                     independent_families=len({f[0] for f in sub}))
            for method in METHODS[1:]:
                a = mean(gain(f, "smooth", method) for f in sub)
                b = mean(gain(f, "rough", method) for f in sub)
                r["smooth_"+method] = a
                r["rough_"+method] = b
                r["I_"+method] = b-a
            orig = r["I_layers"]
            r.update(change_post=r["I_post"]-orig, change_prototype=r["I_prototype"]-orig,
                     retained_post=r["I_post"]/orig if abs(orig) >= 5. else None,
                     retained_prototype=r["I_prototype"]/orig if abs(orig) >= 5. else None,
                     change_mass=r["I_mass_post"]-r["I_mass"])
            r["interaction_order_filter"] = r["change_post"]-r["change_mass"]
            effect.append(r)
    return {"summary": stats, "effects": effect, "cost": costs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "mini"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, records in aggregate(args.split).items():
        file = HERE/(args.split+"_"+name+".csv")
        if args.write:
            file.write_bytes(table(records))
        if file.read_bytes() != table(records):
            raise ValueError("aggregate differs: "+name)
        print(name, len(records))
