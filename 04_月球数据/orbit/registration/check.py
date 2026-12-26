"""复查各折训练范围、统计值和测试点隔离。独立计算平移与仿射的主误差项。"""
import argparse
import csv
import math
import statistics
from pathlib import Path

import numpy as np

from evaluate import HERE, OUTPUT, evaluate, load


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_equal(x, y):
    if abs(float(x)-float(y)) > 1e-6:
        raise ValueError((x, y))


def check(src, out):
    groups = load(src)
    fits = read(out/"fits.csv")
    metrics = read(out/"metrics.csv")
    split = {
        "WE": (lambda s: 2112 <= s < 3264, lambda s: s < 2048 or s >= 3328),
        "W": (lambda s: s >= 2112, lambda s: s < 2048),
        "M": (lambda s: s < 1984 or s >= 3392, lambda s: 2048 <= s < 3328),
        "E": (lambda s: s < 3264, lambda s: s >= 3328),
    }
    if len(fits) != 16 or sum(map(len, groups.values())) != 229:
        raise ValueError("预期 16 组拟合与 229 行观测")
    checked = 0
    for fit in fits:
        key = fit["cohort"], fit["target"]
        fold = fit["fold"]
        inside, outside = split[fold]
        rows = {int(row["track"]): row for row in groups[key]}
        test = [r for r in rows.values() if outside(float(r["sample0"]))]
        train = [rows[int(idx)] for idx in fit["train_ids"].split("|")]
        if (not all(inside(float(p["sample0"])) for p in train) or
                len(test) != int(fit["n_test"]) or len(train) != int(fit["n_train"])):
            raise ValueError("分区不符合 protocol.md")
        for u, v in (("sample0", "line0"), ("sample1", "line1"), ("obs_s", "obs_l")):
            a = [(float(p[u]), float(p[v])) for p in train]
            b = [(float(p[u]), float(p[v])) for p in test]
            if min(math.dist(p, q) for p in a for q in b) < 8:
                raise ValueError("存在过近的训练测试对")
        shift = [statistics.median(float(r["obs_"+d])-float(r["pred_"+d]) for r in train)
                 for d in ("s", "l")]
        check_equal(shift[0], fit["shift_s"])
        check_equal(shift[1], fit["shift_l"])
        raw = [[float(r["obs_"+d])-float(r["pred_"+d]) for d in ("s", "l")] for r in test]
        errors = {"raw": [math.hypot(*x) for x in raw], "shift": [math.dist(x, shift) for x in raw]}
        if int(fit["affine_available"]):
            # 以首个训练点为坐标原点，直接拟合目标坐标，交叉核对残差模型的预测。
            def matrix(group):
                return np.array([[1., float(r["pred_s"])-float(train[0]["pred_s"]),
                                  float(r["pred_l"])-float(train[0]["pred_l"])] for r in group])
            design = matrix(train)
            y = np.array([[float(r["obs_s"]), float(r["obs_l"])] for r in train])
            abc = np.linalg.solve(design.T @ design, design.T @ y)
            errors["affine"] = [math.dist(x, [float(r["obs_s"]), float(r["obs_l"])])
                                for x, r in zip(matrix(test) @ abc, test)]
        for model, values in errors.items():
            rec, = [r for r in metrics if (r["cohort"], r["target"]) == key and
                    r["fold"] == fold and r["area"] == fold and r["model"] == model]
            check_equal(statistics.median(values), rec["p50"])
            check_equal(statistics.quantiles(values, n=10, method="inclusive")[-1], rec["p90"])
            check_equal(max(values), rec["maximum"])
            check_equal(sum(v <= 1 for v in values), rec["within1"])
            checked += 1
    # 人为给每折测试观测加入 (+16,-8) px。训练编号、训练平移和严格复核平移应全部不变。
    for fold, (_, outside) in split.items():
        altered = load(src)
        for rows in altered.values():
            for p in rows:
                if outside(float(p["sample0"])):
                    p["obs_s"] = str(float(p["obs_s"])+16)
                    p["obs_l"] = str(float(p["obs_l"])-8)
        changed = [f for f in evaluate(altered)["fits"] if f["fold"] == fold]
        for new in changed:
            old, = [f for f in fits if f["fold"] == fold and f["cohort"] == new["cohort"]
                    and f["target"] == new["target"]]
            for name in ("train_ids", "strict_ids"):
                if old[name] != new[name]:
                    raise ValueError("训练点随测试扰动变化")
            for name in ("shift_s", "shift_l", "strict_s", "strict_l"):
                check_equal(old[name], new[name])
    print(f"OK: {checked} model/fold summaries, 16 held-region perturbations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"observations.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    check(args.input, args.out)
