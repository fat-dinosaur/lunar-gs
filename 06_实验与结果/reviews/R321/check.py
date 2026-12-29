"""事后核对 E060 公开表，并单独检验各站汇总、列联与上下界。"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from bounds import limits, switch_limits

HERE = Path(__file__).resolve().parent
E60 = HERE.parents[1] / "records/E060"


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def cross(folder):
    table = E60 / "trials.csv"
    expected = json.loads((E60 / "manifest.json").read_text(encoding="utf-8"))["outputs"][table.name]
    check(hashlib.sha256(table.read_bytes()).hexdigest() == expected, "E060 公开表散列")
    source = read(table)
    baseline = {(x["pair"], x["area"], x["method"]): x for x in source}
    check(len(baseline) == len(source), "重复公开记录")
    totals = {"count": 0, "mm": 0}
    worst = 0.

    def same(a, b, name):
        nonlocal worst
        if name.endswith(("_mm", "_delta")):
            err = abs(float(a) - float(b))
            check(err < 1e-8, (name, a, b))
            worst = max(worst, err)
            totals["mm"] += 1
        else:
            check(int(a) == int(b), (name, a, b))
            totals["count"] += 1

    fine = read(folder / "fine.csv")
    obs = read(folder / "observed.csv")
    check(len(fine) == 72 and len(obs) == 126, "记录数")
    for v in fine:
        ref = baseline[v["pair"], v["area"], v["method"]]
        for field in ("n", "gross", "n_f", "fine_bad", "pc_mm", "mae_f_mm", "small_delta", "mid_delta", "severe_delta"):
            same(v[field], ref[field], field)
    for v in obs:
        if v["area"] not in ("lower", "upper", "full") or v["t_mm"] != "1000":
            continue
        for key, gross, mae in ((v["method"], "bad", "mae_mm"), ("M", "M_bad", "M_mae_mm")):
            ref = baseline[v["station"] + "_U", v["area"], key]
            same(v["n"], ref["n"], "n")
            same(v[gross], ref["gross"], "gross")
            same(v[mae], ref["mae_mm"], "mae_mm")
    print("E060", totals, "max_mm", worst)


def summary(folder):
    obs = read(folder / "observed.csv")
    stats = read(folder / "bounds.csv")
    check(len(stats) == 168, "锐界数")
    idx = {(v["station"], v["area"], v["method"], v["t_mm"]): v for v in stats}
    check(len(idx) == len(stats), "记录键重复")
    for v in obs:
        s = idx[v["station"], v["area"], v["method"], v["t_mm"]]
        r = int(s["double_bad"])
        paired = int(v["gate"])
        check(int(v["n"]) == sum(int(v[k]) for k in ("both", "only30", "only270")), "并集")
        check(int(v["M_bad"]) - int(v["bad"]) == int(v["fixed"]) - int(v["new"]) == int(s["gain_vs_M"]), "净减少")
        if v["method"] != "N0":
            check(int(v["changed"]) + int(v["M_near"]) == paired, "门内数")
            switch = switch_limits(paired, int(s["P"]), int(s["H"]), int(v["changed"]))
            check(switch == (int(s["switch_low"]), int(s["switch_high"])), "换解锐界")
        def margin(i):
            return tuple(sum(int(v[k+j if i == 0 else j+k]) for j in "NGD") for k in "NGD")
        a, b = margin(0), margin(1)
        check(sum(a) == sum(b) == paired, "双灯边际")
        lo, hi = limits(a, b, paired, r)
        check((lo, hi) == (2*float(s["paired_r_min"]), 2*float(s["paired_r_max"])), "固定双坏界")
        # 独立公式，以边际方向不平衡减去同向双坏的不平衡。
        gain = (a[2]+b[2]-a[0]-b[0])/2 - int(v["DD"]) + int(v["NN"])
        check(gain == float(s["gain"]), "净效果")
        if paired:
            g0 = (a[2]+b[2]-a[0]-b[0])/2 - (a[2]*b[2]-a[0]*b[0])/paired
            check(math.isclose(g0, float(s["ind_gain"]), abs_tol=1e-8), "独立计算")
    for k, v in idx.items():
        if k[0] != "ABC":
            continue
        stations = [idx[(s, *k[1:])] for s in "ABC"]
        for name in ("gain", "gain_vs_M", "gate", "double_bad", "P", "H", "O"):
            check(sum(float(x[name]) for x in stations) == float(v[name]), "合计")
        for field in ("paired_min", "paired_r_min", "all_min", "all_r_min"):
            check(sum(float(x[field]) for x in stations) >= float(v[field]), "合并下界")
            field = field.replace("_min", "_max")
            check(sum(float(x[field]) for x in stations) <= float(v[field]), "合并上界")
    print("rows", len(obs), "bounds", len(stats))


def verify_guard(folder):
    rows = read(folder / "guard.csv")
    obs = {(v["station"], v["area"]): v for v in read(folder / "observed.csv")
           if v["t_mm"] == "1000" and v["method"] == "edge"}
    check(len(rows) == 12, "距离核查记录数")
    for row in rows:
        v = obs[row["station"], row["area"]]
        for key in ("q", "gate", "changed"):
            check(int(v[key]) == int(row[key]), key)
        check(float(row["archive_max_mm"]) <= 1, "归档数值误差")
        check(abs(float(row["B_m"]) - (float(row["fb_m_px"])/65.8000001 - 1.001)) < 1e-8, "距离门")
        check(int(row["gate_safe"]) <= int(row["gate_far_deep"]), "安全门")
        check(int(v["new"]) <= int(row["changed"]) - int(row["changed_safe"]), "受保护仍新错")
    print("guard", len(rows))


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE
    summary(directory)
    verify_guard(directory)
    cross(directory)
