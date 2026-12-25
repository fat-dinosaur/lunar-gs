"""Verify the reported contrasts directly from the saved scores, without fitting."""
import argparse
import math
from statistics import mean, median
from summarize import HERE, METHODS, PLAN, aggregate, checked, table


def values(items):
    return "|" + "|".join(str(v) for v in items) + "|"


def block(title, subtitle, columns, records):
    return [f"### {title}", "", subtitle, "", values(columns.split()),
            values(["---"] + ["---:"]*(len(columns.split())-1)),
            *[values(row) for row in records], ""]


def render(split):
    families, starts, data, clocks, key = checked(split)
    outputs = aggregate(split)
    for k, rows in outputs.items():
        assert (HERE/(split+"_"+k+".csv")).read_bytes() == table(rows)
    names = list(starts)
    assert len({r["images"] for r in starts.values()}) == 16
    assert len({r["truth"] for r in starts.values()}) == 8
    assert all(float(r["min_du_dx"]) > 0 for r in starts.values())
    for name in names:
        assert starts[name]["truth"] == starts[name.rsplit("-", 1)[0]+"-common"]["truth"]
    for r in data.values():
        assert all(math.isfinite(float(r[k])) for k in ("mae_m", "grad_rms", "hp_rms_m",
                   "depth_error_m", "abs_depth_error_m", "excess_pit_m"))
        assert starts[r["case"]]["reference_depth_m"] == r["reference_depth_m"]
        if int(r["step"]) == 0:
            assert r["sha256"] == starts[r["case"]]["z0"]
    title = "开发" if split == "dev" else "小留出"
    budgets = [int(c["budget_ns"])/1e6 for c in clocks if int(c["order"]) == 0]
    init = [int(c["init_ns"])/1e6 for c in clocks if int(c["order"]) == 0]
    lines = ["## "+title, "",
             f"每双景共同预算为 {min(budgets):.1f}–{max(budgets):.1f} ms，"
             f"中位数 {median(budgets):.1f} ms。另计共同初值中位数 {median(init):.1f} ms。"
             f"扩展投影网格上的最小采样横向导数为 {min(float(r['min_du_dx']) for r in starts.values()):.3f}。", ""]
    cost = [[r["method"], f"{r['steps_min']} / {r['steps_median']:g} / {r['steps_max']}",
             f"{r['wall100_ms']:.1f}", f"{r['cpu100_ms']:.1f}",
             f"{r['unused_max_ms']:.1f}", r["zero"]] for r in outputs["cost"]]
    lines += block("计时", "每行汇总 32 次拟合。步数为最低、中位、最高，100 步用时为中位数，单位 ms。",
                   "方法 步数 100步墙时 100步CPU 最大闲置 零步次数", cost)

    def pair(a, b, fmt=".2f"):
        return f"{a:{fmt}} / {b:{fmt}}"

    def both(rows, field, fmt=".2f"):
        return pair(*(r[field] for r in rows), fmt)

    by_arm = {(r["material"], r["method"], r["rough"]): r for r in outputs["summary"]
              if r["read"] == "equal"}
    accuracy = []
    details = []
    for mat in PLAN["material"]:
        for m in METHODS:
            rows = [by_arm[mat, m, rough] for rough in ("smooth", "rough")]
            if m == "pull" and mat == "learn":
                accuracy.append(["初值", "共同", both(rows, "initial_mm"), "—", "—", "—"])
            accuracy.append([mat, m, both(rows, "mae_mm"), both(rows, "gain_pull_mm", "+.3f"),
                             both(rows, "losses", "d"), both(rows, "worst_gain_mm", "+.2f")])
            details.append([mat, m, both(rows, "gradient_rms", ".4f"), both(rows, "highpass_mm"),
                            both(rows, "true_abs_depth_mm"), both(rows, "paint_excess_mm")])
    lines += block("共同预算下的高程",
                   "每格依次列平滑和粗糙。每侧 8 份双景。相对反查的增益为正表示误差更小。"
                   "落后数以严格负增益计，最差增益取各侧最小值。",
                   "材质 方法 MAE 增益 落后数 最差增益", accuracy)
    lines += block("共同预算下的形状",
                   "每格依次列平滑和粗糙。梯度和高频量每侧 8 份，真坑和伪坑各 4 份。"
                   "伪坑列仅计额外凹陷的正部，未取正部的偏差另见原始汇总。",
                   "材质 方法 梯度RMS(m/m) 高频RMS 真坑深度绝对误差 伪坑额外凹陷", details)

    effects = []
    groups = []
    for r in outputs["effects"]:
        mat, read, label = r["material"], r["read"], r["group"]
        # Independent check using per-case differences, then pairing rough and smooth.
        subset = [f for f in families if label in ("all", *f, "-".join(f[1:]))]
        assert len(subset) == r["paired_conditions"]
        def mae(f, surface, method):
            return 1000*float(data[key(f, surface), mat, method, read]["mae_m"])
        def delta(a, b):
            return mean((mae(f, "rough", a)-mae(f, "rough", b)) -
                        (mae(f, "smooth", a)-mae(f, "smooth", b)) for f in subset)
        def close(x, y):
            assert abs(x-y) < 1.e-6, (x, y)
        for m in METHODS[1:]:
            close(delta("pull", m), r["I_"+m])
        close(delta("layers", "post"), r["change_post"])
        close(delta("mass", "mass_post"), r["change_mass"])
        close(delta("layers", "post")-delta("mass", "mass_post"), r["interaction_order_filter"])
        if label == "all":
            effects.append([read, mat, *[f"{r['I_'+m]:+.3f}" for m in METHODS[1:]],
                            f"{r['change_post']:+.3f}", f"{r['interaction_order_filter']:+.3f}"])
        elif read == "equal" and "-" not in label:
            groups.append([mat, label, len(subset), *[f"{r[k]:+.3f}" for k in
                          ("I_layers", "I_post", "change_post", "change_mass", "interaction_order_filter")]])
    lines += block("粗糙度交互", "每行按 8 个配对条件取均值。各方法列给出 I。"
                   "Δ 为 post 相对 layers 的改变。双差再扣除普通归一化时改变滤波顺序的效应。",
                   "读出 材质 layers post prototype mass mass_post Δ 双差", effects)
    lines += block("共同预算下按种子、坑型、照明拆分",
                   "每次只按一个条件拆分。交叉明细见同组 effects 表。"
                   "每个种子只对应一份母场景，另两种拆分均覆盖两份母场景。",
                   "材质 条件 配对数 原交互 修复交互 Δ 不分层变化 双差", groups)
    return lines


def report():
    lines = ["# 配对核验表", "",
             "长度均用 mm，梯度、计时及计数另标。各行使用相同口径，在组内配对。"
             "每组只有两份独立母场景。读出和符号见[方法](METHODS.md)。", ""]
    for split in ("dev", "mini"):
        lines += render(split)
    return ("\n".join(lines).strip()+"\n").encode("utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = HERE/"tables.md"
    data = report()
    if args.write:
        path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError("different tables")
    print("OK: 32 stereo pairs, 384 fits, 1152 readouts, 132 paired contrasts")
