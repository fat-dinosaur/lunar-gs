"""Read-only result integrity and deterministic per-angle aggregation."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics as st
import sys


HERE = Path(__file__).resolve().parent
ANGLES = ("0", "15", "33", "33.37", "45", "76", "90", "skew")
CASES = ("low", "diagonal", "alias", "rich", "tilt", "fold")
METHODS = ("legacy", "line", "direct", "inverse")


def check(x, why):
    if not x:
        raise RuntimeError(why)


def read(split):
    dev = split == "dev"
    seeds = ("3121",) if dev else ("4919", "5639")
    angles = ("0", "33.37", "45", "skew") if dev else ANGLES
    record = json.loads((HERE/(split+"_run.json")).read_text(encoding="utf8"))
    path = HERE/(split+".csv")
    check(sha256(path.read_bytes()).hexdigest() == record["sha256"], "manifest")
    check(record["threads"] == 1 and record["device"] == "cpu", "threads")
    for k, v in record["sources"].items():
        check(sha256((HERE/k).read_bytes()).hexdigest() == v, k)
    if not dev:
        check(record["sources"] == json.loads((HERE/"lock.json").read_text(encoding="utf8")), "freeze")
    with path.open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    index = {}
    for row in data:
        key = tuple(row[k] for k in ("seed", "angle", "case", "method"))
        for k, val in row.items():
            if k not in ("seed", "angle", "case", "method") and not k.endswith("_sha") and val:
                row[k] = float(val)
                check(math.isfinite(row[k]), k)
        vals = [row[k] for k in ("minus", "center", "plus")]
        check(abs(row["span"]-max(vals)+min(vals)) < 1.e-12, "span")
        check(row["support"] <= row["valid"] and row["update_m"] <= 2.50001, "support")
        index[key] = row
    check(len(index) == len(data) == record["rows"] == len(seeds)*len(angles)*24, "count")
    for s in seeds:
        for a in angles:
            for c in CASES:
                group = [index[s, a, c, m] for m in METHODS]
                for col in ("images_sha", "slopes_sha", "init_sha", "init_mae_m", "valid_sha"):
                    check(len({r[col] for r in group}) == 1, col)
    return data, angles


def summary(split):
    data, angles = read(split)
    lines = ["# "+("开发" if split == "dev" else "新合成留出")+" · 分角度检查", "",
             "前向三列的比较对象为探测器图像。inverse 的对象为两图反采样差，各有连续参照。"
             "不可用原始数值跨定义排名。skew 代表 15° 与 76° 两种视轴。缺失项表示无适用参照。"]
    def average(group, key, m):
        vals = [r[key] for r in group if r["method"] == m and r[key] != ""]
        return f"{st.mean(vals):.5g}" if vals else "—"

    def table(title, note, cols, cases=CASES):
        lines.extend(["", "## "+title, "", note, "",
                      "| 条件 | 角度 | 初值 MAE m | legacy | line | direct | inverse |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for c in cases:
            for a in angles:
                part = [r for r in data if r["case"] == c and r["angle"] == a]
                cells = [" / ".join(average(part, k, m) for k in cols) for m in METHODS]
                init = average(part, "init_mae_m", "direct")
                lines.append(f"| {c} | {a} | {init} | "+" | ".join(cells)+" |")
    table("传感器或反采样差", "每格依次为数值 RMSE、模型方向导数 RMS、方向导数 RMSE。"
          "灰度导数按每米计。", ("image_rmse", "model_rms", "deriv_rmse"))
    table("实际高程拟合", "每格依次为更新 RMS、高程 MAE、耗时秒。前两项单位 m。",
          ("update_m", "mae_m", "seconds"))
    table("代价", "每格依次为真值处三点代价跨度、归一化联合拟合的初始和最终照片代价。"
          "三点跨度使用未另行归一的观测。", ("span", "start_cost", "end_cost"))
    table("断坎边界", "每格依次为两视角至少一侧多交点的比例、多交点区域 RMSE、"
          "原生空洞标志比例、6 与 12 倍采样的图像差 RMS。",
          ("multi_fraction", "multi_rmse", "gap", "reference_gap"), ("fold",))

    lines += ["", "## 共线角度等权平均（不含 skew）", "",
              "| 条件 | 方法 | 图像或差 RMSE | 参照导数 RMS | 模型导数 RMS | 导数 RMSE | 代价跨度 | 更新 RMS m | MAE m |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c in CASES:
        part = [r for r in data if r["case"] == c and r["angle"] != "skew"]
        for m in METHODS:
            vals = [average(part, key, m) for key in ("image_rmse", "ref_rms", "model_rms",
                    "deriv_rmse", "span", "update_m", "mae_m")]
            lines.append(f"| {c} | {m} | "+" | ".join(vals)+" |")
    lines += ["", "## 每个角度的单次拟合耗时中位数", "", "单位 s。包含初始化和末次诊断。", "",
              "| 角度 | legacy | line | direct | inverse |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for a in (*angles, "all"):
        row = [st.median(r["seconds"] for r in data if r["method"] == m
                         and (a == "all" or r["angle"] == a)) for m in METHODS]
        lines.append(f"| {a} | "+" | ".join(f"{v:.4f}" for v in row)+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    phase = sys.argv[1]
    check(phase in ("dev", "holdout"), "phase")
    text = summary(phase)
    out = HERE/(phase+"_tables.md")
    if out.exists():
        check(text == out.read_text(encoding="utf8"), "summary mismatch")
    else:
        out.write_text(text, encoding="utf8", newline="\n")
    print("Verified", phase)
