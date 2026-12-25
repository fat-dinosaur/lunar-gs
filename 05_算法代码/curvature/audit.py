"""Audit the locked source digests, coverage, metric identities and summaries."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
from study import OPTIONS, verified

HERE = Path(__file__).resolve().parent
METHODS = ["robust", "init", "init_mean", "pyramid", "anchor", "uniform", "slope",
           "slope_half", "unbalanced", "centers", "curvature"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(seed):
    run = json.loads((HERE / f"run{seed}.json").read_text(encoding="utf8"))
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf8"))
    check(run["seed"] == seed and run["methods"] == OPTIONS, "wrong configuration")
    check(run["files"] == lock["files"], "unlocked source")
    check([g["angle"] for g in run["groups"]] == [16, 4], "groups")
    for group in run["groups"]:
        check(group["initialization_exact"], "changed initialization")
        check(max(group["repeat_max_abs"].values()) == 0, "batch instability")
    def table(name, world):
        path = HERE / f"{name}{seed}.csv"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == run["reports"][path.name],
              f"changed {path.name}")
        index = {}
        with path.open(encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["angle"]), int(row["diameter_m"]), row["light"], row["method"])
                if world:
                    key += (row["world"],)
                check(key not in index and int(row["terrain"]) == seed, "key collision")
                for col, value in row.items():
                    if col.endswith(("_m", "coverage")):
                        row[col] = float(value)
                        check(math.isfinite(row[col]), "invalid measurement")
                        if col.endswith("coverage"):
                            check(row[col] == 1, "not full coverage, review before reporting")
                index[key] = row
        return index
    pairs, worlds = table("pairs", False), table("worlds", True)
    check((len(pairs), len(worlds)) == (88, 264), "unexpected dimensions")
    cells = [(a, d, l) for a in (16, 4) for d in (8, 12) for l in ("fixed", "change")]
    def equal(a, b):
        check(math.isclose(a, b, abs_tol=1.e-12), "metric discrepancy")
    for cell in cells:
        for m in METHODS:
            k = cell + (m,)
            p = pairs[k]
            err, maes = [], []
            for w in "PMF":
                row = worlds[k + (w,)]
                base = worlds[cell + ("robust", w)]
                check(row["mask_sha"] == p["mask_sha"] == base["mask_sha"], "different masks")
                check(row["image_sha"] == base["image_sha"], "different observation")
                equal(row["D_true_m"], base["D_true_m"])
                diff = row["D_m"] - row["D_true_m"]
                equal(abs(diff), row["D_ae_m"])
                equal(abs(diff), p[w+"_ae_m"])
                err.append(diff)
                maes.append(row["mae_m"])
            equal(p["L_m"], abs(err[0] - err[1]))
            equal(p["signed_m"], err[0] - err[1])
            equal(p["MF_ae_m"], abs(err[1] - err[2]))
            equal(p["mae_m"], mean(maes))
    return pairs, worlds, cells


def report(seed):
    pairs, worlds, cells = read(seed)
    def avg(rows, keys):
        return " | ".join(f"{mean(row[k] for row in rows):.4f}" for k in keys.split())
    lines = [f"## 地形 {seed} " + ("开发" if seed == 3 else "冻结复核"), "",
             "各法 8 格均值。P、M、F 为各世界的缘底高差绝对误差，MF 为 M−F 对比绝对误差。", "",
             "| 方法 | L | P | M | F | MF | MAE |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in METHODS:
        rows = [pairs[k + (m,)] for k in cells]
        lines.append(f"| {m} | " + avg(rows, "L_m P_ae_m M_ae_m F_ae_m MF_ae_m mae_m") + " |")
    lines += ["", "逐格主比较。ΔL 为稳健匹配减候选，正值为候选误差较小。", "",
              "| 视角 | 直径 | 第二视图光照 | 稳健 L | 候选 L | ΔL | 候选 P | 候选 M | 候选 F | 稳健 MAE | 候选 MAE |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in cells:
        a, d, light = k
        base, cand = (pairs[k + (m,)] for m in ("robust", "curvature"))
        label = "设计光" if light == "fixed" else "变光"
        lines.append(f"| ±{a}° | {d} | {label} | {base['L_m']:.4f} | {cand['L_m']:.4f} | "
                     f"{base['L_m']-cand['L_m']:+.4f} | " + avg([cand], "P_ae_m M_ae_m F_ae_m") +
                     f" | {base['mae_m']:.4f} | {cand['mae_m']:.4f} |")
    lines += ["", "各世界 8 格均值。缘和底列为对应区域的预测中位数与参考中位数之差的绝对值。", "",
              "| 方法 | 世界 | 缘底高差误差 | 缘误差 | 底误差 | 像元 MAE |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for m in ("robust", "pyramid", "slope_half", "curvature"):
        for w in "PMF":
            rows = [worlds[k + (m, w)] for k in cells]
            lines.append(f"| {m} | {w} | " + avg(rows, "D_ae_m rim_ae_m floor_ae_m mae_m") + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    verified()
    parts = ["# 曲率实验实测表", "单位均为 m。独立内区、共同内区、共同环与共同底覆盖均为 100%。"
             "两地形分开汇总。表内按原始数值计算后保留四位小数。",
             report(3), report(9)]
    text = "\n\n".join(parts) + "\n"
    dest = HERE / "tables.md"
    if dest.exists():
        check(dest.read_text(encoding="utf8") == text, "summary mismatch")
    else:
        dest.write_text(text, newline="\n", encoding="utf8")
    print("OK: 528 world rows, 176 paired rows, 4 repeated batches, frozen sources and summaries.")
