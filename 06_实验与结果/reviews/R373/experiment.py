"""R373 可重算的人工多核对照。该脚本为作者复核，不作独立验收。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

from scenes import RIG, cases, joint, linear, shifted, r76
import numpy as np
import scipy


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def absmax(x):
    return float(abs(x).max(initial=0.))


def evaluate(answer, truth, expected, all_support):
    out = answer.report.copy()
    out["kernel_mae_mm"] = float(np.mean(abs(answer.delta_m-expected))*1000)
    out["step_mm"] = (answer.delta_m*1000).tolist()
    for i, side in enumerate(("left", "right")):
        old, new, target = answer.before[i], answer.after[i], truth[i]
        fixed = old["alpha"] >= .2
        common = all_support[i]
        visible = fixed & (new["alpha"] >= .2)
        err = new["z"]-target["z"]
        edge = linear.edges(common)
        original_pairs = linear.edges(fixed)
        de = joint._differences(err.ravel(), edge)
        # 三类量分开：渲染高差破坏、离真值差多远、支持是否变化。
        out[side] = dict(fixed_pixels=int(fixed.sum()), common_pixels=int(common.sum()),
                         fixed_edges=len(original_pairs), common_edges=len(edge),
                         lost=int((fixed & (new["alpha"] < .2)).sum()),
                         gained=int((~fixed & (new["alpha"] >= .2)).sum()),
                         mae_mm=float(abs(err[common]).mean()*1000) if common.any() else None,
                         edge_mae_mm=float(abs(de).mean()*1000) if len(edge) else None,
                         max_error_mm=absmax(err[common])*1000 if common.any() else None,
                         max_edge_error_mm=absmax(de)*1000 if len(de) else None,
                         over_50mm=int((abs(err[common]) > .05).sum()) if common.any() else None,
                         gray_change=absmax(new["image"]-old["image"]),
                         alpha_change=absmax(new["alpha"]-old["alpha"]),
                         center_change_mm=absmax((new["z"]-old["z"])[visible])*1000
                         if visible.any() else None)
    return out


def sheet_replay(state, eye):
    """由两个屏幕边际得到秩二平面。独立重合成两眼用于可见门对照。"""
    raw = linear.splats(RIG, state, eye, sheet=True)
    A, total, _ = linear.ordered(raw, state["xyz"][:, 2], state["id"])
    shape = RIG.height, RIG.width
    support = np.asarray(raw.sum(axis=0)).ravel()
    contribution = A.T @ total
    return dict(image=((A@state["gray"])*total).reshape(shape), alpha=total.reshape(shape),
                z=(A@state["xyz"][:, 2]).reshape(shape),
                visibility=np.divide(contribution, support, out=np.zeros_like(support),
                                     where=support > 0))


def run(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    report = {"python": platform.python_version(), "numpy": np.__version__,
              "scipy": scipy.__version__, "cases": {}}
    for name, (src, h, weight, target_step, photo) in cases():
        data = {"photo_budget": photo, "arms": {}}
        report["cases"][name] = data
        # 所有求解结束才构造比较对象。求解函数不接收 target_step。
        answers = {}
        for mode in joint.MODES:
            path = outdir/f"{name}_{mode}.npz"
            answers[mode] = joint.update(RIG, src, h, weight, mode=mode, output=path)
        reference = r76.views(RIG, shifted(src, target_step))
        all_support = [np.logical_and.reduce([reference[i]["alpha"] >= .2] +
                       [ans.after[i]["alpha"] >= .2 for ans in answers.values()])
                       for i in (0, 1)]
        for mode, result in answers.items():
            path = outdir/f"{name}_{mode}.npz"
            data["arms"][mode] = {**evaluate(result, reference, target_step, all_support),
                                   "sha256": digest(path)}
        plane = answers["sheet"]
        vol = answers["envelope"]
        data["plane_step_delta_m"] = absmax(plane.delta_m-vol.delta_m)
        data["plane_output_gap"] = max(absmax(x[k]-y[k])
                                       for x, y in zip(plane.after, vol.after, strict=True)
                                       for k in ("image", "alpha", "z"))
        # 另从二维边际构造秩二平面直接重放两眼，不向平面提供 G 的第三维。
        data["plane_marginal_error"] = max(
            absmax((linear.splats(RIG, vol.state, i)-linear.splats(RIG, vol.state, i, True)).data)
            for i in (0, 1))
        data["plane_replay_error"] = 0.
        for state, views in ((src, vol.before), (vol.state, vol.after)):
            for i in (0, 1):
                check = sheet_replay(state, i)
                data["plane_replay_error"] = max(
                    data["plane_replay_error"], *(absmax(check[k]-views[i][k]) for k in check))
                np.testing.assert_array_equal(check["visibility"] >= .5, views[i]["visibility"] >= .5)
    return report


def table(report, path):
    """每行固定场景和算法。空域保留为空。完整试步明细可由 JSON 模式重放。"""
    rows = []
    for name, scene in report["cases"].items():
        for method, item in scene["arms"].items():
            sol = item["solver"]
            row = dict(case=name, mode=method, photo_pairs=scene["photo_budget"].get("pairs", 0),
                       fraction=item["fraction"], attempts=len(item["trials"]),
                       active=item["eligible"], frozen=item["frozen"], moved=item["moved"],
                       first_step_mm=item["step_mm"][0],
                       kernel_mae_mm=item["kernel_mae_mm"], overlaps=item["overlap_pairs"],
                       inversions=item["overlap_inversions"], global_change=item["global_order_changed"],
                       lost_visible=item["lost_visibility"], relative_joint_drift=item["moment_drift"],
                       max_d_change_mm=1000*item["max_edge_m"] if item["left_edges"] else None,
                       upper_mm=1000*item["certified_m"] if item["left_edges"] else None,
                       max_h_change_mm=1000*item["max_second_m"] if item["left_edges"] else None,
                       max_linear_error_m=item["frozen_linear_error_m"] if item["protected"] else None,
                       resort_error_m=item["resort_error_m"] if item["protected"] else None,
                       identity_error_m=item["identity_error_m"] if item["protected"] else None,
                       max_weight_tv=item["max_weight_tv"] if item["protected"] else None,
                       plane_step_delta_m=scene["plane_step_delta_m"],
                       plane_replay_error=scene["plane_replay_error"],
                       plane_output_gap=scene["plane_output_gap"],
                       plane_marginal_error=scene["plane_marginal_error"],
                       sha256=item["sha256"])
            row.update({"pre_"+k: v for k, v in sol.items()})
            for side in ("left", "right"):
                row.update({side+"_"+k: v for k, v in item[side].items()})
            rows.append(row)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--table", type=Path)
    a = p.parse_args()
    report = run(a.out)
    if a.table:
        table(report, a.table)
    else:
        print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
