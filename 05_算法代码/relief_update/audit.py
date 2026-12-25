"""Validate the sealed inputs and summarize the saved synthetic measurements."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent


def digest(file):
    return sha256((BASE / file).read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read():
    plan = json.loads((BASE / "lock.json").read_text(encoding="utf8"))
    run = json.loads((BASE / "run.json").read_text(encoding="utf8"))
    require(run["results_sha256"] == digest("results.csv"), "measurement digest")
    require(run["lock_sha256"] == digest("lock.json"), "lock digest")
    for file, value in plan["files"].items():
        require(digest(file) == value, file)
    require(run["device"] == "cpu" and run["threads"] == 1, "wrong runtime")
    require(run["repeats_equal"] == [plan["tests"][i][:2] for i in (0, -1)], "repeats")
    pairs = [(a, b) for a, b, _ in plan["tests"]]
    methods = list(plan["methods"])
    raw = {}
    with (BASE / "results.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            k = int(row["seed"]), row["case"], row["method"]
            require(k not in raw, "duplicate")
            for field, val in row.items():
                if field in ("case", "method") or field.endswith("_sha"):
                    continue
                row[field] = float(val)
                require(math.isfinite(row[field]), field)
            for field in ("multi0", "multi1", "valid", "usable", "common", "updated"):
                require(0 <= row[field] <= 1, field)
            require(row["common"] <= row["usable"] <= row["valid"], "coverage")
            require(row["updated"] <= row["valid"], "updated outside mask")
            require(abs(row["bias_m"]) <= row["mae_m"] <= row["max_point_m"], "MAE")
            for sigma in (2, 3, 5):
                diff = row[f"est_sd_{sigma}m"]-row[f"true_sd_{sigma}m"]
                require(abs(diff-row[f"sd_bias_{sigma}m"]) < 1.e-10, "sd bias")
                require(abs(diff) <= row[f"sd_ae_{sigma}m"]+1.e-10, "sd absolute error")
            raw[k] = row
    require(set(raw) == {(a, b, m) for a, b in pairs for m in methods}, "missing cells")
    for key in pairs:
        records = [raw[key+(m,)] for m in methods]
        require(records[0]["updated"] == 0, "modified initial heights")
        for col in ("images_sha", "slopes_sha", "init_sha", "common_sha",
                    "increment_m", "n", "true_sd_3m", "common"):
            require(len({r[col] for r in records}) == 1, "pair mismatch "+col)
    return pairs, methods, raw


def tables(pairs, methods, raw):
    def entries(m):
        return [raw[k+(m,)] for k in pairs]
    def avg(m, v):
        return mean(row[v] for row in entries(m))
    def label(k):
        return f"{k[0]} {k[1]}"
    def gain(k, m, v):
        return raw[k+(m,)][v] - raw[k+("gs",)][v]
    lines = [
        "# E007 人工小块冻结检查",
        "",
        "单位 m。17 个配置等权，未按像元数加权。共同 MAE 在每组 6 法均通过诊断的内区交集上计算。"
        "其余主指标包含固定内区全部像元。σ 是光斑高斯尺度。SD 指光斑内高程标准差。"
        "SD 误差列、光斑均值误差列均先逐点取绝对值。SD 偏差列保留符号。",
        "",
        "## 分方法均值", "",
        "| 方法 | 格网 MAE | 共同 MAE | 均值误差 σ3 | SD 误差 σ2 | SD 误差 σ3 | SD 误差 σ5 | SD 偏差 σ3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in methods:
        cols = ["mae_m", "common_mae_m", "level_ae_3m", "sd_ae_2m", "sd_ae_3m",
                "sd_ae_5m", "sd_bias_3m"]
        lines.append(f"| {m} | " + " | ".join(f"{avg(m, c):.4f}" for c in cols) + " |")
    lines += ["", "## 逐配置保留初值与精化", "",
              "Δ 为初值减完整 GS，正值表示改善。覆盖指完整 GS 的初始可更新率、最终可用率，以及全部方法的共同可用率。",
              "",
              "| 编号与条件 | 初值 MAE | GS MAE | Δ MAE | 初值 SD 误差 σ3 | GS SD 误差 σ3 | Δ SD 误差 | 覆盖 | GS 秒 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for k in pairs:
        base, r = raw[k+("initial",)], raw[k+("gs",)]
        cov = " / ".join(f"{r[c]:.1%}" for c in ("valid", "usable", "common"))
        lines.append(f"| {label(k)} | {base['mae_m']:.4f} | {r['mae_m']:.4f} | "
                     f"{gain(k, 'initial', 'mae_m'):+.4f} | {base['sd_ae_3m']:.4f} | "
                     f"{r['sd_ae_3m']:.4f} | {gain(k, 'initial', 'sd_ae_3m'):+.4f} | "
                     f"{cov} | {r['seconds']:.2f} |")
    lines += ["", "## 配对诊断", "",
              "Δ 为对照减完整 GS，正值表示完整 GS 误差较小。"
              "改善数按未舍入值计算。最小 Δ 即最不利的配置。",
              "",
              "| 指标 | 对照 | 改善数 | 平均 Δ | 最小 Δ | 最不利配置 |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for v in ("sd_ae_3m", "level_ae_3m", "mae_m", "p95_m", "max_point_m"):
        for m in methods:
            if m == "gs":
                continue
            gains = {k:gain(k, m, v) for k in pairs}
            worst = min(gains, key=gains.get)
            wins = sum(a > 0 for a in gains.values())
            lines.append(f"| {v} | {m} | {wins}/{len(pairs)} | {mean(gains.values()):+.4f} | "
                         f"{gains[worst]:+.4f} | {label(worst)} |")
    lines += ["", "## 单线程 CPU 耗时", "",
              "单位秒。每次独立调用包含返回影像和覆盖诊断。128² 只有一次计分计时。",
              "",
              "| 方法 | 96² 最快 | 96² 中位 | 96² 最慢 | 128² |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for m in methods:
        t = [row["seconds"] for row in entries(m) if row["n"] == 96]
        big = [row["seconds"] for row in entries(m) if row["n"] == 128]
        lines.append(f"| {m} | {min(t):.3f} | {median(t):.3f} | {max(t):.3f} | {big[0]:.3f} |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    text = tables(*read())
    path = BASE / "tables.md"
    if path.exists():
        require(path.read_text(encoding="utf8") == text, "summary mismatch")
    else:
        path.write_text(text, encoding="utf8", newline="\n")
    print("Checked source digests, 17 x 6 records, inputs, coverage, paired statistics and timing.")
