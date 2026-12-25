"""Recheck digests and paired arithmetic of this synthetic trial, without a fit."""
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"relief_update"
DIRECT = ("gs", "joint", "pair", "linear", "quad", "sinc", "difference")


def check(ok, what):
    if not ok:
        raise RuntimeError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def read():
    plan = json.loads((HERE/"lock.json").read_text(encoding="utf8"))
    run = json.loads((HERE/"run.json").read_text(encoding="utf8"))
    check(run["lock_sha256"] == digest(HERE/"lock.json"), "lock digest")
    check(run["device"] == "cpu" and run["threads"] == 1, "device")
    check(run["repeats"] == [[211, "nominal"], [521, "large"], [613, "fine97"]], "repeats")
    for key, value in (plan["files"] | run["outputs"]).items():
        check(digest(OLD/"lock.json" if key == "forward_lock" else HERE/key) == value, key)
    frozen = json.loads((OLD/"lock.json").read_text(encoding="utf8"))
    for name, value in frozen["files"].items():
        check(digest(OLD/name) == value, name)
    check(plan["tests"][:17] == frozen["tests"], "original test cases")
    # Only this worktree's own previous synthetic manifest is used.
    # Compare array hashes, not other experiments or saved pixel data.
    old_run = json.loads((OLD/"run.json").read_text(encoding="utf8"))
    check(digest(OLD/"results.csv") == old_run["results_sha256"], "previous synthetic manifest")
    old = {(int(r["seed"]), r["case"], r["method"]): r for r in table(OLD/"results.csv")}
    pairs = [(seed, label) for seed, label, _ in plan["tests"]]
    methods = list(plan["methods"])
    records = {}
    for row in table(HERE/"results.csv"):
        key = (int(row["seed"]), row["case"], row["method"])
        check(key not in records, "duplicate")
        for field, value in row.items():
            if field in ("case", "method") or field.endswith("sha"):
                continue
            row[field] = float(value)
            check(math.isfinite(row[field]), field)
        check(0 < row["common"] <= row["usable"] <= row["valid"] <= 1, "coverage")
        check(row["common"] <= row["matched"] <= row["valid"], "sampling")
        check(abs(row["bias_m"]) <= row["mae_m"] <= row["max_point_m"], "height")
        for d in (2, 3, 5):
            bias = row[f"est_sd_{d}m"]-row[f"true_sd_{d}m"]
            check(abs(bias-row[f"sd_bias_{d}m"]) < 1.e-10, "roughness identity")
            check(abs(bias) <= row[f"sd_ae_{d}m"]+1.e-10, "roughness inequality")
        records[key] = row
    check(set(records) == {k+(m,) for k in pairs for m in methods}, "case matrix")
    for k in pairs:
        group = [records[k+(m,)] for m in methods]
        for col in ("images_sha", "init_sha", "slopes_sha", "valid_sha", "exposure_sha",
                    "common_sha", "valid", "common", "n", "true_sd_3m"):
            check(len({r[col] for r in group}) == 1, "pair alignment "+col)
        if k in pairs[:17]:
            for m, prev in (("gs", "gs"), ("initial", "initial"), ("prior", "prior_only")):
                r, p = records[k+(m,)], old[k+(prev,)]
                for field in ("images_sha", "init_sha", "slopes_sha", "dem_sha"):
                    check(r[field] == p[field], "forward hashes "+field)
        else:
            check(group[0]["n"] == 97, "extra size")
    return pairs, methods, records



def phase_summary():
    rows = table(HERE/"phase.csv")
    check(len(rows) == 264, "phase rows")
    text = ["## 无先验解析相位扫描", "",
            "每行 33 个相对视差相位。位移量列是最佳高度相对真值的绝对偏差，单位 m。"
            "导数列是无噪代价在真值处对米制高度的一阶导数绝对值均值。"
            "含噪列仅指二次代价的白噪声期望。边界命中指两种测量任一触及 ±1 m。",
            "",
            "| 斜率 | 核 | 无噪平均 | 无噪最大 | 含噪平均 | 含噪最大 | 导数 | 边界命中 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for geom in ("nominal", "balanced"):
        for kernel in ("linear", "cubic", "sinc", "quad"):
            part = [r for r in rows if r["geometry"] == geom and r["kernel"] == kernel]
            check({float(r["phase"]) for r in part} == {i/16 for i in range(-16, 17)}, "phase grid")
            clean, noisy, grad = ([abs(float(r[k])) for r in part]
                                  for k in ("clean_delta_m", "noisy_quadratic_delta_m",
                                            "clean_derivative_per_m"))
            limits = sum(int(r["at_limit"]) for r in part)
            text.append(f"| {geom} | {kernel} | {mean(clean):.4f} | {max(clean):.3f} | "
                        f"{mean(noisy):.4f} | {max(noisy):.3f} | {mean(grad):.3g} | {limits} |")
    return text


def summarize(pairs, methods, r):
    main = pairs[:17]
    def values(m, col, keys=main):
        return [r[k+(m,)][col] for k in keys]
    def label(k):
        return f"{k[0]} {k[1]}"
    def diff(k, m, col):
        return r[k+(m,)][col] - r[k+("gs",)][col]
    lines = ["# 冻结反向采样对照", "",
             "高度、均值及标准差误差单位 m。主表按原 17 组等权。SD 指窗口内高程标准差，"
             "均值与 SD 误差均先逐点取绝对值，偏差列保留符号。"
             "共同 MAE 用每组所有方法的共同支持，其他误差按固定内区、含未更新点计算。", "",
             "## 原 17 组平均", "",
             "| 方法 | SD 误差 σ3 | SD 误差 σ2 | SD 误差 σ5 | SD 偏差 σ3 | 均值误差 σ3 | MAE | 共同 MAE | P95 | 最大值平均 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in methods:
        stats = [mean(values(m, col)) for col in ("sd_ae_3m", "sd_ae_2m", "sd_ae_5m",
                 "sd_bias_3m", "level_ae_3m", "mae_m", "common_mae_m", "p95_m", "max_point_m")]
        lines.append(f"| {m} | " + " | ".join(f"{v:.4f}" for v in stats)+" |")
    lines += ["", "## 逐组主量", "",
              "粗尺度与精细初值都计入前 17 组。最后两行为 97² 追加检查，不纳入均值。", "",
              "| 组 | " + " | ".join(methods) + " | 共同覆盖 |",
              "| --- | " + " ---: |"*len(methods) + " ---: |"]
    for k in pairs:
        a = [r[k+(m,)] for m in methods]
        lines.append(f"| {label(k)} | " + " | ".join(f"{v['sd_ae_3m']:.4f}" for v in a)
                     + f" | {a[0]['common']:.2%} |")

    lines += ["", "## 原 17 组配对差", "",
              "Δ = 对照减去 gs。正值为 gs 误差更小，胜平负均从 gs 角度统计，按未舍入值判别。"
              "最小与最大列给出 Δ 以及对应组。", "",
              "| 误差 | 对照 | 平均 Δ | 胜 / 平 / 负 | 最小 Δ | 最大 Δ |",
              "| --- | --- | ---: | ---: | --- | --- |"]
    for col in ("sd_ae_3m", "mae_m", "level_ae_3m", "p95_m", "max_point_m"):
        for m in methods:
            if m == "gs" or (col in ("p95_m", "max_point_m") and m not in DIRECT):
                continue
            data = [(diff(k, m, col), label(k)) for k in main]
            lo, hi = min(data), max(data)
            d = [v for v, _ in data]
            counts = f"{sum(v > 0 for v in d)} / {d.count(0.)} / {sum(v < 0 for v in d)}"
            lines.append(f"| {col} | {m} | {mean(d):+.5f} | {counts} | "
                         f"{lo[0]:+.5f} ({lo[1]}) | {hi[0]:+.5f} ({hi[1]}) |")
    lines += ["", "## 精细初值明细", "",
              "每格为起伏误差 σ3 / 均值误差 σ3 / 逐格 MAE。", "",
              "| 组 | " + " | ".join(["initial", "prior", *DIRECT]) + " |",
              "| --- |" + " ---: |"*(2+len(DIRECT))]
    for k in pairs:
        if k[1] in ("precise", "fine97"):
            vals = []
            for m in ("initial", "prior", *DIRECT):
                row = r[k+(m,)]
                vals.append(" / ".join(f"{row[col]:.4f}"
                            for col in ("sd_ae_3m", "level_ae_3m", "mae_m")))
            lines.append(f"| {label(k)} | " + " | ".join(vals) + " |")
    lines += ["", "## 单线程 CPU 墙钟秒", "",
              "96² 列为 16 组中位数。其他列各为单次。", "",
              "| 方法 | 96² | 128² | 97² 613 | 97² 919 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for m in methods:
        times = values(m, "seconds", pairs)
        lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in
                     (median(times[:16]), *times[16:])) + " |")
    lines += ["", *phase_summary()]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    result = summarize(*read())
    out = HERE/"tables.md"
    if out.exists():
        check(out.read_text(encoding="utf8") == result, "tables")
    else:
        out.write_text(result, encoding="utf8", newline="\n")
    print("OK: 190 paired records, 51 prior array hashes, 264 phase records, tables.")
