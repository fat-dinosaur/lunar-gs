"""Check committed hashes and recompute summary arithmetic. No fitting."""
import csv
import json
import math
from statistics import mean
import sys
sys.dont_write_bytecode = True

from study import HERE, check_lock, digest, fingerprint, CASES


def check(ok):
    if not ok:
        raise ValueError("inconsistent record")


def table(name):
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summary(seed):
    metadata = json.loads((HERE / f"run{seed}.json").read_text(encoding="utf8"))
    check(metadata["files"] == fingerprint() and metadata["threads"] == 1)
    check(metadata["seed"] == seed and metadata["device"] == "cpu")
    for name, value in metadata["reports"].items():
        check(digest(HERE / name) == value)
    rows = table(f"worlds{seed}.csv")
    check(len(rows) == len(CASES)*3)
    seen = {}
    method_masks = {}
    result = [f"## 母地形 {seed}", "",
              "| 设置 | 角度 | g | 范围 | 共用区 | 保守区 | 初值 MAE | 拟合 MAE | 跨设置 MAE | L | P | M | F | 秒 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, angles, pitch, size, mode in CASES:
        group = [r for r in rows if r["case"] == label]
        check([r["world"] for r in group] == list("PMF"))
        check(len({r["shared_sha"] for r in group}) == 1)
        err = []
        for r in group:
            check(int(r["terrain"]) == seed and tuple(int(r[k]) for k in "ab") == angles)
            check(r["backend"] == mode and float(r["gsd_m"]) == pitch)
            check(float(r["half_range_m"]) == size)
            check(0 <= float(r["conservative"]) <= float(r["coverage"]) <= 1)
            check(0 < float(r["common_coverage"]) <= float(r["shared_coverage"]) <= float(r["coverage"]))
            check(min(float(r[k]) for k in ("rim_coverage", "floor_coverage")) >= .75)
            for k in ("shared_init_mae_m", "shared_mae_m", "common_mae_m"):
                check(math.isfinite(float(r[k])) and float(r[k]) >= 0)
            key = angles, pitch, r["world"]
            check(seen.setdefault(key, r["observation_sha"]) == r["observation_sha"])
            check(method_masks.setdefault(pitch, r["common_sha"]) == r["common_sha"])
            diff = float(r["D_m"])-float(r["D_true_m"])
            check(abs(abs(diff)-float(r["D_ae_m"])) < 1.e-10)
            err.append(diff)
        loss = abs(err[0]-err[1])
        check(abs(loss-float(group[0]["L_m"])) < 1.e-10)
        def avg(name):
            return mean(float(r[name]) for r in group)
        ma = " | ".join(f"{avg(k):.4f}" for k in
                        ("shared_init_mae_m", "shared_mae_m", "common_mae_m"))
        ae = " | ".join(f"{abs(d):.4f}" for d in err)
        result.append(f"| {label} | {angles[0]}°/{angles[1]}° | {pitch} | ±{size:g} | "
                      f"{avg('shared_coverage'):.1%} | {avg('conservative'):.1%} | "
                      f"{ma} | {loss:.4f} | {ae} | {metadata['world_seconds'][label]:.2f} |")
    result += ["", "跨设置共同内区覆盖为 " + "，".join(
        f"{pitch:g} m/格 {float(next(r['common_coverage'] for r in rows if float(r['gsd_m'])==pitch)):.2%}"
        for pitch in method_masks) + "。"]
    return "\n".join(result)


if __name__ == "__main__":
    check_lock()
    common = table("common.csv")
    check(len(common) == 3 and len({r["mask_sha"] for r in common}) == 1)
    parts = ["# 同格距、同支持的模拟小块检查",
             "高程、搜索半宽及误差单位均为 m。g 为 m/格。共用区是单个设置三世界的有效交集，"
             "保守区是三世界分别要求全搜索范围几何支持后的平均有效比例。分母均为去掉四边各 8 格的内区。"
             "初值及拟合 MAE 使用共用区，跨设置列使用同格距所有设置、所有世界的交集。"
             "每个 MAE 对 P、M、F 等权。L 为配对高差误差，P、M、F 列为各自的绝对高差误差。"
             "耗时为三次拟合合计。首行含首次调用开销。", summary(3), summary(9)]
    text = "\n\n".join(parts) + "\n"
    file = HERE / "tables.md"
    if file.exists():
        check(file.read_text(encoding="utf8") == text)
    else:
        file.write_text(text, encoding="utf8", newline="\n")
    print("Verified 48 rows, 16 pairs, input and mask consistency, digests, summary.")
