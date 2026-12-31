"""R373 可重算的人工多核对照。该脚本为作者复核，不作独立验收。"""
import argparse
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


def evaluate(answer, truth, expected):
    out = answer.report.copy()
    out["kernel_mae_mm"] = float(np.mean(abs(answer.delta_m-expected))*1000)
    out["step_mm"] = (answer.delta_m*1000).tolist()
    for i, side in enumerate(("left", "right")):
        old, new, target = answer.before[i], answer.after[i], truth[i]
        fixed = old["alpha"] >= .2
        common = fixed & (new["alpha"] >= .2) & (target["alpha"] >= .2)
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
                         max_error_mm=absmax(err[common])*1000,
                         max_edge_error_mm=absmax(de)*1000,
                         over_50mm=int((abs(err[common]) > .05).sum()),
                         gray_change=absmax(new["image"]-old["image"]),
                         alpha_change=absmax(new["alpha"]-old["alpha"]),
                         center_change_mm=absmax(new["z"]-old["z"])*1000)
    return out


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
        for mode, result in answers.items():
            path = outdir/f"{name}_{mode}.npz"
            data["arms"][mode] = {**evaluate(result, reference, target_step),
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
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.out), sort_keys=True, allow_nan=False, indent=2))
