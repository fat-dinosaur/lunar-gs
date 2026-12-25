"""Audit and tabulate the two frozen synthetic manifests without rerunning fits."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as stats


HERE = Path(__file__).resolve().parent
CASES = ("plane", "null", "noise", "weak", "pit", "fold", "edge")
OPT = ("legacy", "line", "sensor")
METHODS = ("initial", "prior", *OPT)


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def read(name, fields):
    with (HERE/name).open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {tuple(r[k] for k in fields): r for r in rows}
    check(len(rows) == len(indexed), "duplicate result")
    return indexed


def verified(split, seeds):
    record = json.loads((HERE/(split+"_run.json")).read_text(encoding="utf8"))
    check(record["threads"] == 1 and record["device"] == "cpu", "CPU threads")
    check(tuple(record["cases"]) == CASES and tuple(record["seeds"]) == seeds, "cases")
    check(record["sources"] == json.loads((HERE/"lock.json").read_text(encoding="utf8")), "lock")
    for k, v in (record["files"] | record["sources"]).items():
        check(hashlib.sha256((HERE/k).read_bytes()).hexdigest() == v, k)
    f = read(split+"_forward.csv", ("seed", "case", "method"))
    h = read(split+"_fits.csv", ("seed", "case", "method"))
    p = read(split+"_probes.csv", ("condition", "method"))
    check(len(p) == 15 and len(f) == len(seeds)*21 and len(h) == len(seeds)*35, "rows")
    for seed in map(str, seeds):
        for case in CASES:
            group = [h[seed, case, m] for m in METHODS]
            for col in ("image_sha", "init_sha", "valid_sha", "valid", "depth_true_m"):
                check(len({r[col] for r in group}) == 1, "pair alignment")
            for r in group:
                check(0 <= float(r["update_max_m"]) <= 2.50001, "bound")
                if r["depth_true_m"]:
                    check(abs(float(r["depth_est_m"])-float(r["depth_true_m"])) ==
                          float(r["depth_ae_m"]), "pit")
            for m in OPT:
                row = f[seed, case, m]
                costs = [float(row["cost_"+k]) for k in ("minus", "center", "plus")]
                check(abs(max(costs)-min(costs)-float(row["cost_span"])) < 1.e-15, "cost")
                if case in ("null", "noise") and m != "legacy":
                    for k in ("d_max", "cost_span", "cost_grad_norm"):
                        check(float(row[k]) < 1.e-9, "null response")
    return f, h, p


def summarize():
    _, _, development = verified("dev", (4117,))
    seeds = ("6203", "7019", "8527")
    f, h, p = verified("holdout", tuple(map(int, seeds)))
    check(development == p, "probes")
    def mean(source, c, method, key):
        data = [source[s, c, method][key] for s in seeds]
        if not any(data):
            return "—"
        value = stats.mean(float(v) for v in data)
        return f"{value:.6g}"
    def table(source, title, methods, labels, keys, cases=CASES):
        head = ["条件", "方法", *labels]
        lines.extend(["", "## "+title, "", "| "+" | ".join(head)+" |",
                      "| --- | --- |"+" ---: |"*len(keys)])
        for c in cases:
            for m in methods:
                avg = [mean(source, c, m, k) for k in keys]
                lines.append("| "+" | ".join([c, m, *avg])+" |")
    lines = ["# 三个留出种子的等权均值", "",
             "固定内区去四边各 6 格。辐亮度及其误差为灰度单位，方向导数为灰度/m。"
             "代价为灰度平方量纲，拟合代价另在曝光归一化空间计算。"
             "高程、坑深和更新以 m 计。缺少可定义坑深的组用破折号。"]
    table(f, "固定真实灰度的成像与几何导数", OPT,
          ["图像 RMSE", "射线导数 RMS", "模型导数 RMS", "导数 RMSE", "两步长差 RMS", "原生空洞率"],
          ["photo_rmse", "d_ref", "d_model", "d_rmse", "d_step_gap", "unsupported"])
    table(f, "高度扰动代价", OPT,
          ["−0.5 m", "中心", "+0.5 m", "跨度", "方向导数", "梯度范数"],
          ["cost_minus", "cost_center", "cost_plus", "cost_span", "cost_dir", "cost_grad_norm"])
    table(f, "多交点断坎", OPT,
          ["视角一多交点率", "视角二多交点率", "多交点图像 RMSE", "其余图像 RMSE", "多交点导数 RMSE"],
          ["multi0", "multi1", "folded_rmse", "unfolded_rmse", "folded_d_rmse"], ("fold",))
    table(h, "联合拟合", METHODS,
          ["可更新比例", "更新 RMS", "最大更新的均值", "高程 MAE", "坑深绝对误差", "用时 s"],
          ["valid", "update_rms_m", "update_max_m", "mae_m", "depth_ae_m", "seconds"])
    table(h, "曝光归一化的联合拟合诊断", OPT,
          ["初始代价", "最终代价", "初始行内灰度 RMS", "最终行内灰度 RMS", "原生空洞率"],
          ["photo_start", "photo_end", "ac_start", "ac_end", "empty"])
    lines.extend(["", "## 逐种子配对明细", "", "误差差值为 line 减 legacy，负值表示 line 较好。", "",
                  "| 种子 | 条件 | legacy 更新 RMS | line 更新 RMS | 图像 RMSE 差 | 导数 RMSE 差 | MAE 差 m | 坑深误差差 m |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for s in seeds:
        for c in CASES:
            def delta(src, k):
                a, b = (src[s, c, m][k] for m in ("line", "legacy"))
                return f"{float(a)-float(b):+.6g}" if a else "—"
            upd = [f"{float(h[s, c, m]['update_rms_m']):.6g}" for m in ("legacy", "line")]
            vals = [delta(f, "photo_rmse"), delta(f, "d_rmse"), delta(h, "mae_m"), delta(h, "depth_ae_m")]
            lines.append("| "+" | ".join([s, c, *upd, *vals])+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    report = summarize()
    path = HERE/"tables.md"
    if path.exists():
        check(path.read_text(encoding="utf8") == report, "tables changed")
    else:
        path.write_text(report, encoding="utf8", newline="\n")
    print("Verified source hashes, 28 scenes, 84 forward runs, 140 fit records, probes and tables.")
