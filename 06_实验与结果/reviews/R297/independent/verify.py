"""R297 两组已披露模拟。独立重跑公开三臂，核全图，再按裁区重算统计。

默认仅从 local/R297/{dev6,dev8}/<i>.npz 读取本轮预测。--baselines
只重跑基线。标准输出为 CSV，进度与核对结果写入标准错误。
不导入本轮主程序，不读取其评分。旧方法复用各自公开实现，评分独立。
"""
import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
import sys

import numpy as np

REVIEWS = Path(__file__).resolve().parents[2]
PREDICTIONS = REVIEWS.parents[1] / "local" / "R297"
sys.path.insert(0, str(REVIEWS))
try:
    from R273 import upstream
    from R273.scene import generator as six
    from R285 import stereo
    from R286 import solver
    from R286.challenge import generator as eight
finally:
    sys.path.pop(0)

CROP = np.s_[4:52, 18:86]
BASE = ("seed", "reverse", "witness")


def render(group, i):
    if group == "dev6":
        frames, truth = six.render(i)
        cam = solver.Camera(six.F, six.B, six.CX, six.CY)
    else:
        frames, optics, truth = eight.render(i)
        cam = solver.Camera(**optics)
    frames.setflags(write=False)
    return frames, cam, truth


def replay(frames, cam):
    left, right = upstream.image_costs(frames)
    joint = upstream.paths((left + right) / 2, frames[0])
    seed = upstream.D[np.argmin(joint, axis=-1)]
    reverse = stereo.predict(frames, arm="reverse")
    witness = solver.solve(frames, cam, arm="witness").disparity
    return dict(seed=seed, reverse=reverse, witness=witness)


def load_checked(path, reference):
    with np.load(path, allow_pickle=False) as archive:
        keys = archive.files
        if len(keys) != len(set(keys)) or not {*BASE, "main"}.issubset(keys):
            raise ValueError(f"{path.name} 重复键或缺少必需预测臂")
        result = {}
        for arm in sorted(keys):
            a = archive[arm]
            if (a.shape != (56, 104) or a.dtype.kind not in "iuf"
                    or not np.all(np.isfinite(a) & (a > 0))):
                raise ValueError(f"{path.name} {arm} 视差无效")
            if arm in reference:
                wrong = a != reference[arm]
                if wrong.any():
                    v, u = np.argwhere(wrong)[0]
                    raise ValueError(
                        f"{path.parent.name}/{path.name} {arm} 不同点 {wrong.sum()}，"
                        f"首个 (v,u)=({v},{u})，存档 {a[v,u]}，复算 {reference[arm][v,u]}"
                    )
            result[arm] = np.asarray(a, dtype=np.float64)
    return result


@dataclass
class Totals:
    n: int = 0
    bad: int = 0
    fixed: int = 0
    lost: int = 0
    px: float = 0.
    metres: float = 0.
    fine_n: int = 0
    fine_sum: float = 0.
    one_n: int = 0
    one_sum: float = 0.

    def accumulate(self, other):
        for field in fields(self):
            name = field.name
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def row(self):
        return (self.n, self.bad, self.fixed, self.lost, self.px / self.n,
                self.metres / self.n, self.fine_n,
                self.fine_sum / self.fine_n if self.fine_n else "",
                self.one_n, self.one_sum / self.one_n if self.one_n else "")


def evaluate(truth, cam, predictions):
    d = truth["disparity"][CROP]
    left, right = truth["visible"]
    one = np.logical_xor(left[CROP], right[CROP])
    seed_error = np.abs(predictions["seed"][CROP] - d)
    fine = seed_error <= .5
    old_bad = seed_error > 1.
    scale = cam.f * cam.b
    for arm, array in predictions.items():
        estimate = array[CROP]
        px = np.abs(estimate - d)
        metres = np.abs(scale / estimate - scale / d)
        bad = px > 1.
        fixed = np.count_nonzero(old_bad & ~bad)
        lost = np.count_nonzero(~old_bad & bad)
        if bad.sum() != old_bad.sum() + lost - fixed:
            raise RuntimeError("大错增减计数不守恒")
        yield arm, Totals(px.size, int(bad.sum()), fixed, lost, float(px.sum()),
                          float(metres.sum()), int(fine.sum()), float(px[fine].sum()),
                          int(one.sum()), float(px[one].sum()))


def verify(baselines):
    output = []
    names = None
    count = 0
    for group, size in (("dev6", 6), ("dev8", 8)):
        pooled = {}
        for i in range(size):
            frames, cam, truth = render(group, i)
            reference = replay(frames, cam)
            if baselines:
                predictions = reference
            else:
                path = PREDICTIONS / group / f"{i}.npz"
                predictions = load_checked(path, reference)
                count += sum(a.size for a in reference.values())
            if names is None:
                names = set(predictions)
            if set(predictions) != names:
                raise ValueError(f"{group}/{i} 各景预测键不一致")
            for arm, totals in evaluate(truth, cam, predictions):
                pooled.setdefault(arm, Totals()).accumulate(totals)
                output.append((group, i, arm, *totals.row()))
        for arm, totals in pooled.items():
            output.append((group, "pooled", arm, *totals.row()))
    # 所有输入验证完成后才输出，避免把半张表当成全量复算。
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("group", "scene", "arm", "n", "bad", "fixed", "lost",
                     "mae_px", "mae_m", "fine_n", "fine_px", "one_n", "one_px"))
    writer.writerows(output)
    status = "基线复跑，未读本轮预测" if baselines else f"三臂逐点相等，共 {count} 点"
    print(status, file=sys.stderr)
    try:
        from psutil import Process
        print(f"峰值工作集 {Process().memory_info().peak_wset / 2**20:.1f} MiB", file=sys.stderr)
    except (ImportError, AttributeError):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", action="store_true", help="只复跑三条旧基线")
    verify(parser.parse_args().baselines)
