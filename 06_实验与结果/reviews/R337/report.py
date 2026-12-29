"""R337. Score the frozen traces without torch or access to imagery."""
import csv
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(41001, 41005))
TRUE = (0., 1.2)
BIAS = (-.6, 0., .6)
ARMS = ("C", "R", "P", "F2", "HC", "HP", "HF2")
STEPS = (0, 1, 10, 40)


def need(ok, what):
    if not ok:
        raise ValueError(what)


def read(name):
    result = {}
    with (HERE / name).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (int(r.pop("seed")), float(r.pop("truth")), float(r.pop("bias")), r.pop("arm"))
            if "step" in r:
                key += int(r.pop("step")),
            need(key not in result, "duplicate")
            result[key] = {k: float(v) for k, v in r.items()}
            need(all(isfinite(x) for x in result[key].values()), "nonfinite")
    return result


def summarize(t, truth, arm, step):
    def val(seed, bias, field="e", time=step):
        return t[seed, truth, bias, arm, time][field]

    def avg(field, offsets=BIAS, time=step):
        return fmean(val(s, b, field, time) for s, b in product(SEEDS, offsets))

    d = [val(s, .6)-val(s, -.6) for s in SEEDS]
    loo = [fmean(d[:i]+d[i+1:]) for i in range(4)]
    def passed(s, b):
        diff = val(s, b)-val(s, b, "e", 0)
        return diff <= (.02 if b == 0 else -.05)
    return dict(e=[avg("e", [b]) for b in BIAS], D=fmean(d), D_by_seed=d,
                positive=sum(x > 0 for x in d), negative=sum(x < 0 for x in d),
                loo=[min(loo), max(loo)], abs_D=fmean(map(abs, d)),
                passes_by_bias=[sum(passed(s, b) for s in SEEDS) for b in BIAS],
                success=[s for s in SEEDS if all(passed(s, b) for b in BIAS)],
                good_mae=avg("mae", [0]), bad_e=avg("e", [-.6, .6]),
                bad_read=avg("read_e", [-.6, .6]), bad_mae=avg("mae", [-.6, .6]),
                read_D=avg("read_e", [.6])-avg("read_e", [-.6]),
                good_read_mae=avg("read_mae", [0]), mse=avg("mse"),
                changed=avg("reordered", BIAS, 1)/3872, support=avg("set_changed", BIAS, 1)/3872)


def gates(r):
    f, a, b = r["F2"], r["C"], r["P"]
    def best(k):
        return min(a[k], b[k])
    return dict(center_reproduced=a["D"] > 0 and a["positive"] >= 3,
                reverse_reproduced=r["R"]["D"] < 0 and r["R"]["negative"] >= 3,
                enough=len(f["success"]) >= 3, asymmetry=f["abs_D"] <= .8*best("abs_D"),
                repair=f["bad_e"] <= best("bad_e")-.02,
                preserve=f["good_mae"] <= best("good_mae")+.01,
                shared_read=f["bad_read"] <= best("bad_read")+.01,
                joint_support=r["HF2"]["bad_e"] < min(r["HC"]["bad_e"], r["HP"]["bad_e"]))


def main():
    t, a = read("trace.csv"), read("initial.csv")
    expect = product(SEEDS, TRUE, BIAS)
    need(set(t) == set(product(SEEDS, TRUE, BIAS, ARMS, STEPS)), "traces")
    need(set(a) == set(product(SEEDS, TRUE, BIAS, ARMS+("F1", "F3"))), "initial")
    for key in expect:
        base = t[key+("C", 0)]
        for arm in ARMS:
            first = t[key+(arm, 0)]
            need(all(first[k] == base[k] for k in ("e", "mae", "read_e", "read_mae")), "initial")
            need(first["mse"] == a[key+(arm,)]["mse"], "same input")
            need(first["participations"] == a[key+(arm,)]["n"], "same support")
        for arms in (("C", "R", "P", "F2", "F1", "F3"), ("HC", "HP", "HF2")):
            need(len({a[key+(arm,)]["n"] for arm in arms}) == 1, "participants")
    need(min(r["min_valid"] for r in t.values()) >= .9, "coverage")
    out = {}
    for truth in TRUE:
        r = {arm: summarize(t, truth, arm, 40) for arm in ARMS}
        out[truth] = dict(results=r, gates=gates(r))
    both = {arm: sorted(set.intersection(*(set(out[x]["results"][arm]["success"])
                                           for x in TRUE))) for arm in ARMS}
    initial = {}
    for arm in ARMS+("F1", "F3"):
        rows = [(k, x) for k, x in a.items() if k[3] == arm]
        def count(field):
            return sum(k[2]*x[field] < 0 for k, x in rows if k[2])
        initial[arm] = dict(miss=sum(x["miss"] for _, x in rows)/sum(x["n"] for _, x in rows),
                            changed=fmean(x["flips"]/3872 for _, x in rows),
                            descent=count("descent"), frozen=count("frozen_descent"),
                            near_tangent=sum(x["near_tangent"] for _, x in rows))
    changes = {}
    for arm in ARMS:
        pairs = [(t[k[:-1]+(0,)], r) for k, r in t.items()
                 if k[2] != 0 and k[3] == arm and k[-1] == 40]
        changes[arm] = {label: dict(initial=fmean(x[label] for x, _ in pairs),
                                     end=fmean(y[label] for _, y in pairs),
                                     worse=sum(y[label] > x[label] for x, y in pairs),
                                     better=sum(y[label] < x[label] for x, y in pairs))
                        for label in ("e", "mae", "read_e", "read_mae", "mse")}
    answer = dict(scenes=out, biased_changes=changes, both=both, probe=initial, min_valid=min(r["min_valid"] for r in t.values()),
                  min_weight=min(r["min_weight"] for r in t.values()),
                  start_front=all(v for scene in out.values() for k, v in scene["gates"].items()
                                  if k != "reverse_reproduced"))
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
