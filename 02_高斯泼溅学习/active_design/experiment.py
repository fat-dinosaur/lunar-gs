"""固定预算合成试验入口。无网络、训练或外部数据依赖。"""

import os

# 限制本进程，不更改用户或系统设置。
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_info, threadpool_limits

from ranking import Prior, crop, select
from synthetic import forward, grid, scene

HERE = Path(__file__).resolve().parent


def output(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, (float, np.floating))
                                 else v) for k, v in record.items()})


def evaluate(s, rule, c, choices, h0, h1, detector):
    """选片锁定后才渲染。用同一个检测器计算所有选择的性能。

    在给定 guide 和模拟场景参数后，anchor 和新影像仍是独立高斯噪声。
    用高斯 CDF 积分减少测量噪声的蒙特卡洛方差，另保留一次真实噪声抽样计数。
    """
    w = rule.protected_filters if detector == "guarded" else rule.filters
    sigma = np.sqrt(c["sigma_new"]**2 + 2*c["sigma_ref"]**2)
    threshold = ndtri(1 - c["alpha"])
    active = np.linalg.norm(w, axis=1) > 0.5
    ref = s.appearance(*grid(c["grid_half_m"])).ravel()
    anchor = crop(s.anchor, c["pad_m"]).ravel()

    def assess(means):
        mu = np.einsum("inp,ip->in", means - ref, w) / sigma
        power = ndtr(mu - threshold) * active[:, None]
        draw = np.einsum("inp,ip->in", means + s.future_noise[:, None, :] - anchor, w)
        return power, (draw > threshold*sigma)

    null, test0 = assess(h0)
    power, test1 = assess(h1)
    hidden = s.secret_index
    estimate = ndtr(c["depth_m"]*rule.scores[detector]/sigma - threshold) * active
    records = {}
    for name, i in choices.items():
        records[name] = {
            "pick": i,
            "false_alarm": null[i, 0],
            "power": power[i, hidden],
            "worst5": power[i].min(),
            "predicted": estimate[i],
            "null_hits": int(test0[i, 0]),
            "pit_hits": int(test1[i, hidden]),
            "reject_no_direction": int(not active[i]),
        }
    return records


def summarize(condition, records, trials, detector):
    rows = []
    for policy in records[0]:
        data = [r[policy] for r in records]
        row = dict(condition=condition, policy=policy, trials=trials)
        row["different_from_target"] = sum(d["pick"] != r[detector]["pick"]
                                           for d, r in zip(data, records))
        for key in ("false_alarm", "power", "worst5", "predicted"):
            row[key] = np.mean([d[key] for d in data])
            if key != "predicted":
                delta = np.array([r[detector][key] - r[policy][key] for r in records])
                row["delta_"+key] = delta.mean()
                row["se_"+key] = delta.std(ddof=1) / np.sqrt(trials)
        for key in ("null_hits", "pit_hits", "reject_no_direction"):
            row[key] = sum(d[key] for d in data)
        rows.append(row)
    return rows


def diagnostics(trial, s, rules):
    """同一池的逐片诊断。另给出关掉视差-光度交叉项时的分数。"""
    rows = []
    for i, (camera, sun) in enumerate(zip(s.cameras, s.sun_delta)):
        rows.append(dict(trial=trial, texture=s.appearance.family, i=i,
                         tx=camera[0], ty=camera[1], dsx=sun[0], dsy=sun[1],
                         angle_deg=np.degrees(rules["free"].scores["angle"][i]),
                         texture_score=rules["free"].scores["texture"][i],
                         fixed_sun=rules["fixed_sun"].scores["hull"][i],
                         locked=rules["locked"].scores["hull"][i],
                         free=rules["free"].scores["hull"][i],
                         separate=rules["free"].scores["separate"][i],
                         mixture=" ".join(f"{v:.5f}" for v in rules["free"].mixture[i])))
    return rows


def public_prior(c):
    """排序器不能访问模拟种子、场景分布、隐藏深度、误差或验收条件。"""
    return Prior(c["grid_half_m"], c["pad_m"], c["guide_smoothing_m"],
                 tuple(tuple(row) for row in c["templates_xy_width_m"]))


def run(c, dest):
    prior = public_prior(c)
    cases = {name: [] for name in c["conditions"]}
    guarded = {name: [] for name in c["conditions"]}
    texture = []
    example = []
    for trial in range(c["trials"]):
        s = scene(c, trial)
        # 同一候选池、同一首图，三种信息条件。压力试验沿用 free 的选择。
        rules = {
            "fixed_sun": select(s.guide, s.cameras, np.zeros_like(s.sun_delta), True, prior),
            "locked": select(s.guide, s.cameras, s.sun_delta, False, prior),
            "free": select(s.guide, s.cameras, s.sun_delta, True, prior),
        }
        texture.append(s.appearance.family)
        picks = [r.choices()["hull"] for r in rules.values()]
        if not example and len(set(picks)) == 3:
            example = diagnostics(trial, s, rules)
        for condition in cases:
            rule = rules.get(condition, rules["free"])
            choices = rule.choices()
            h0, h1 = forward(s, condition, c)
            for detector, target in (("hull", cases), ("guarded", guarded)):
                target[condition].append(evaluate(s, rule, c, choices, h0, h1, detector))
    for detector, results, filename in (("hull", cases, "summary.csv"),
                                        ("guarded", guarded, "guarded.csv")):
        rows = []
        for condition, records in results.items():
            rows.extend(summarize(condition, records, len(records), detector))
        output(dest / filename, rows)
    if example:
        output(dest / "switch.csv", example)
    by_texture = []
    for family in ["all", *c["textures"]]:
        ids = [i for i, f in enumerate(texture) if f == family or family == "all"]
        if not ids:
            continue
        row = dict(texture=family, trials=len(ids))
        for other in ("locked", "fixed_sun"):
            row["switched_vs_"+other] = sum(cases["free"][i]["hull"]["pick"] !=
                                            cases[other][i]["hull"]["pick"] for i in ids)
        for condition in ("fixed_sun", "free"):
            for policy in ("angle", "texture", "sun", "separate", "hull"):
                row[condition+"_"+policy] = np.mean([cases[condition][i][policy]["power"]
                                                      for i in ids])
        by_texture.append(row)
    output(dest / "textures.csv", by_texture)


def prepare_output(path):
    dest = path.resolve()
    allowed = (HERE, (HERE.parents[1] / "local").resolve())
    if not any(dest.is_relative_to(folder) for folder in allowed):
        raise ValueError("use a directory under active_design/ or this worktree's local/")
    dest.mkdir(exist_ok=True, parents=True)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dest = prepare_output(args.out)
    c = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        pools = [(p["internal_api"], p["version"], p["num_threads"]) for p in threadpool_info()]
        if any(n > 1 for _, _, n in pools):
            raise RuntimeError("thread limit")
        print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy",
              scipy.__version__, "pools", pools)
        run(c, dest)


if __name__ == "__main__":
    main()
