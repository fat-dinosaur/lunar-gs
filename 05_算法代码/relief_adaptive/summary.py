"""Predefined paired summaries and selection audit. No candidate generation."""
import sys
import numpy as np
from protocol import HERE, digest, read_table, read_json, check, committed, verify

METRICS = ("local_m", "depth_m", "mae_m")
TITLES = ("6 m 高差", "坑深", "高程")
PAIRS = (("adaptive_gs", "adaptive_inv"), ("gs", "inv"), ("simple_gs", "simple_inv"),
         ("adaptive_gs", "initial"), ("adaptive_inv", "initial"),
         ("adaptive_gs", "gs"), ("adaptive_inv", "inv"),
         ("adaptive_gs", "simple_gs"), ("adaptive_inv", "simple_inv"))


def data(split):
    verify(split)
    info = read_json(HERE/(split+"_run.json"))
    meta = read_json(HERE/(split+"_evaluation.json"))
    manifest = HERE/(split+"_predictions.csv")
    check(info["manifest_sha256"] == digest(manifest), "changed manifest")
    if split == "blind":
        check(meta["prediction_commit"] == committed(manifest), "changed prediction commit")
    for p, expected in meta["outputs"].items():
        check(digest(HERE/p) == expected, p)
    scores = read_table(HERE/(split+"_scores.csv"))
    groups = read_table(HERE/(split+"_regions.csv"))
    labels = [r["case"] for r in read_table(manifest)]
    methods = info["methods"]
    grid = {(r["case"], r["method"]): r for r in scores}
    check(len(scores) == len(grid) == 9*len(labels) == 9*info["n"], "scores")
    check(len(groups) == 5*len(labels), "regions")
    for k in labels:
        collection = [grid[k, m] for m in methods]
        for field in ("slope", "wave", "precision", "texture", "world", "weight",
                      "support", "accepted", "simple", "true_depth_m"):
            check(len(set(r[field] for r in collection)) == 1, "unpaired "+field)
        for row in collection:
            check(abs(abs(float(row["depth_bias_m"]))-float(row["depth_m"])) < 1.e-9, "depth")
            check(0 <= float(row["weight"]) <= float(row["accepted"]) <= float(row["support"]) <= 1,
                  "gate")
        parts = {r["region"]:r for r in groups if r["case"] == k}
        for a, b in (("accepted", "rejected"), ("supported", "unsupported")):
            check(int(parts[a]["pixels"])+int(parts[b]["pixels"]) == 1089, "area")
            for m in ("gs", "inv", "initial", "adaptive_gs", "adaptive_inv"):
                check(abs((float(parts[a][m])+float(parts[b][m]))/1089
                          -float(grid[k, m]["mae_m"])) < 1.e-9, "MAE identity")
    return methods, labels, grid, groups


def table(split):
    methods, keys, grid, groups = data(split)
    ref = [grid[k, "initial"] for k in keys]

    def field(name):
        return np.array([r[name] for r in ref])

    def get(m, col):
        return np.array([float(grid[k, m][col]) for k in keys])

    def triple(m):
        return np.column_stack([get(m, col) for col in METRICS])

    def text(values):
        return " / ".join(f"{x:.4f}" for x in values)

    def mask_stats(subset):
        return " | ".join(f"{get('initial', name)[subset].mean():.1%}"
                          for name in ("support", "simple", "accepted", "weight"))

    where = "盲式" if split == "blind" else "开发"
    lines = [f"# {where}合成对照 · {len(keys)} 场", "",
             "误差与偏差单位 m。每场同权，所有固定内区点计入。移动比例为绝对更新大于 10⁻⁶ m。"
             "高差为相隔 6 m 的水平与竖直点对。坑深偏差保留符号。", "",
             "| 方法 | 高差误差 | 坑深误差 | 高程 MAE | 坑深偏差 | 移动比例 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in methods:
        stats = [get(m, col).mean() for col in (*METRICS, "depth_bias_m")]
        lines.append(f"| {m} | "+" | ".join(f"{x:.5f}" for x in stats)
                     +f" | {get(m, 'moved').mean():.1%} |")
    worlds = field("world")
    ids = np.unique(worlds)
    check(len(ids) == len(keys)//6 and all((worlds == w).sum() == 6 for w in ids), "blocks")
    draws = np.random.default_rng(407).integers(0, len(ids), (5000, len(ids)))
    lines += ["", "## 配对差与最坏退化", "",
              "前项减后项，负值表示前项较好。区间按地形整组重抽 5000 次。"
              "胜、平、负按未舍入值。最大差列给出最不利的场次。", "",
              "| 前项 | 后项 | 量 | 平均差 | 95% 区间 | 胜 / 平 / 负 | 最大差与场次 |",
              "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for a, b in PAIRS:
        d = triple(a)-triple(b)
        per_world = np.array([d[worlds == w].mean(0) for w in ids])
        ci = np.quantile(per_world[draws].mean(1), [.025, .975], axis=0)
        for j, title in enumerate(TITLES):
            v = d[:, j]
            count = f"{(v<0).sum()} / {(v==0).sum()} / {(v>0).sum()}"
            lines.append(f"| {a} | {b} | {title} | {v.mean():+.5f} | "
                         f"[{ci[0,j]:+.5f}, {ci[1,j]:+.5f}] | {count} | "
                         f"{v.max():+.5f} {keys[int(v.argmax())]} |")
    strata = [("全部", np.ones(len(keys), bool))]
    for title, col in (("坡度", "slope"), ("波长", "wave"),
                       ("初值", "precision"), ("纹理", "texture")):
        for v in np.unique(field(col)):
            strata.append((title+" "+v, field(col) == v))
    for t in ("ordinary", "hard"):
        for v in ("coarse", "medium", "fine"):
            strata.append((t+" "+v, (field("texture") == t) & (field("precision") == v)))
    lines += ["", "## 分层可靠性", "",
              "支持为中心有效且邻域覆盖足够的点。简单通过与自适应通过分别为二值接受和权重大于零。"
              "平均权重包含全部零权重点。", "",
              "| 条件 | 场 | 支持 | 简单通过 | 自适应通过 | 平均权重 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, mask in strata:
        lines.append(f"| {name} | {mask.sum()} | {mask_stats(mask)} |")
    lines += ["", "## 分层误差", "", "每格依次为高差误差 / 坑深误差 / 高程 MAE。", "",
              "| 条件 | 初值 | gs | inv | adaptive_gs | adaptive_inv |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, mask in strata:
        vals = [text(triple(m)[mask].mean(0)) for m in
                ("initial", "gs", "inv", "adaptive_gs", "adaptive_inv")]
        lines.append(f"| {name} | "+" | ".join(vals)+" |")
    lines += ["", "## 筛选审查", "",
              "按像元汇总 MAE。最后两列为固定候选优于初值的点数占各行比例。"
              "accepted 和 rejected 划分整区，supported 与 unsupported 是另一种划分。"
              "supported_rejected 是二者交集中的有支持但未通过点。", "",
              "| 区域 | 点数 | 初值 | gs | inv | adaptive_gs | adaptive_inv | gs 改善率 | inv 改善率 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ("accepted", "rejected", "supported", "unsupported", "supported_rejected"):
        part = [r for r in groups if r["region"] == name]
        count = sum(int(row["pixels"]) for row in part)
        def value(col, fmt):
            if not count:
                return "—"
            return format(sum(float(row[col]) for row in part)/count, fmt)
        vals = [value(m, ".5f") for m in ("initial", "gs", "inv", "adaptive_gs", "adaptive_inv")]
        vals += [value(m+"_helps", ".1%") for m in ("gs", "inv")]
        lines.append(f"| {name} | {count} | "+" | ".join(vals)+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    phase = sys.argv[1]
    report = table(phase)
    p = HERE/(phase+"_tables.md")
    if p.exists():
        check(p.read_text(encoding="utf8") == report, "report")
    else:
        p.write_text(report, encoding="utf8", newline="\n")
    print("Verified", p.name)
