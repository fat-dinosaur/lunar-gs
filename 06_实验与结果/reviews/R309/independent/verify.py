"""R309 三视合成开发集复算。输出 CSV，进度写标准错误。

--base 仅重跑三旧臂和两个事后机会界。默认再核 local/R309 下的预测。
复用旧算法和公开生成器，不读本轮算法或评分。oracle_* 只用于事后评分。
"""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np

REVIEWS = Path(__file__).resolve().parents[2]
CACHE = REVIEWS.parents[1] / "local" / "R309"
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
ORACLES = ("oracle_seed", "oracle_witness")


def generate(group, i):
    if group == "dev6":
        images, truth = six.render(i)
        camera = solver.Camera(six.F, six.B, six.CX, six.CY)
    else:
        images, calibration, truth = eight.render(i)
        camera = solver.Camera(**calibration)
    images.setflags(write=False)
    return images, camera, truth


def replay(images, camera):
    equal = upstream.image_costs(images).mean(axis=0)
    return dict(seed=upstream.D[upstream.paths(equal, images[0]).argmin(axis=-1)],
                reverse=stereo.predict(images, arm="reverse"),
                witness=solver.solve(images, camera, arm="witness").disparity)


def choices(full):
    # 先裁剪，再将越界邻居重复为本点。只检查值域，不为重复值计票。
    a = np.pad(full[CROP], 1, mode="edge")
    return np.stack((full[CROP], a[:-2, 1:-1], a[2:, 1:-1],
                     a[1:-1, :-2], a[1:-1, 2:]))


def check_arm(arm, value, reference):
    if value.shape != (56, 104) or value.dtype.kind not in "iuf":
        raise ValueError(f"{arm} 非全图实数视差")
    if arm in BASE:
        wrong = value != reference[arm]
    else:
        wrong = value != reference["witness"]
        wrong[CROP] = ~np.any(choices(reference["witness"]) == value[CROP], axis=0)
    if np.any(wrong):
        y, x = np.argwhere(wrong)[0]
        raise ValueError(f"{arm} 不满足基线相等或候选约束，共 {wrong.sum()} 点，"
                         f"首个 (v,u)=({y},{x})，输出 {value[y,x]}")


def load(path, reference):
    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        if (len(names) != len(data.files) or not names.issuperset((*BASE, "main"))
                or names.intersection(ORACLES)):
            raise ValueError(f"{path} 预测键缺失、重复或与事后界重名")
        result = {}
        for arm in sorted(names):
            a = data[arm]
            try:
                check_arm(arm, a, reference)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            result[arm] = a.astype(float, copy=False)
    return result


def oracle(full, d):
    """按裁区内逐点绝对视差误差最小选取，平局依次本点、上、下、左、右。"""
    a = full[CROP]
    h, w = a.shape
    out = np.empty_like(d)
    for y, x in np.ndindex(a.shape):
        neighbors = (a[v, u] for v, u in ((y, x), (y-1, x), (y+1, x), (y, x-1), (y, x+1))
                     if 0 <= v < h and 0 <= u < w)
        out[y, x] = min(neighbors, key=lambda t: abs(d[y, x] - t))
    expected = np.abs(choices(full) - d).min(axis=0)
    if not np.array_equal(np.abs(out - d), expected):
        raise ValueError("逐点穷举与向量复核不一致")
    return out


def transitions(old, bad):
    fixed = np.count_nonzero(old & ~bad)
    lost = np.count_nonzero(~old & bad)
    if old.sum() - fixed + lost != bad.sum():
        raise ArithmeticError("跨一像素计数不守恒")
    return fixed, lost


def summarize(group, scene, cases):
    d, fb, one = [np.concatenate([case[k] for case in cases]) for k in range(3)]
    values = {arm: np.concatenate([case[3][arm] for case in cases]) for arm in cases[0][3]}
    seed = np.abs(values["seed"] - d)
    witness = np.abs(values["witness"] - d)
    fine = seed <= .5
    for arm, estimate in values.items():
        px = np.abs(estimate - d)
        bad = px > 1
        fixed, lost = transitions(seed > 1, bad)
        w_fixed, w_lost = transitions(witness > 1, bad)
        yield dict(group=group, scene=scene, arm=arm, n=d.size, bad=bad.sum(),
                   fixed=fixed, lost=lost, fine_n=fine.sum(),
                   fine_px=px[fine].mean() if fine.any() else "",
                   mae_px=px.mean(), mae_m=np.abs(fb/estimate - fb/d).mean(),
                   one_n=one.sum(), one_bad=bad[one].sum(),
                   one_px=px[one].mean() if one.any() else "",
                   w_fixed=w_fixed, w_lost=w_lost)


def verify(base):
    rows, keys = [], None
    for group, size in (("dev6", 6), ("dev8", 8)):
        cases = []
        for i in range(size):
            images, camera, truth = generate(group, i)
            reference = replay(images, camera)
            full = reference if base else load(CACHE / group / f"{i}.npz", reference)
            if keys is None:
                keys = set(full)
            if set(full) != keys:
                raise ValueError(f"{group}/{i} 预测键与首景不一致")
            d = truth["disparity"][CROP]
            left, right = truth["visible"]
            one = np.logical_xor(left[CROP], right[CROP])
            values = {arm: val[CROP] for arm, val in full.items()}
            values.update(oracle_seed=oracle(reference["seed"], d),
                          oracle_witness=oracle(reference["witness"], d))
            case = (d, np.full(d.shape, camera.f * camera.b), one, values)
            rows.extend(summarize(group, i, [case]))
            cases.append(case)
        rows.extend(summarize(group, "pooled", cases))
        status = "仅复跑旧臂" if base else f"三基线逐点一致，另核 {len(keys)-3} 臂候选与裁外"
        print(f"{group} 共 {size} 景，{status}", file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    try:
        from psutil import Process
        print(f"峰值工作集 {Process().memory_info().peak_wset / 2**20:.1f} MiB", file=sys.stderr)
    except (AttributeError, ImportError):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true", help="仅重跑旧臂和事后机会界")
    verify(parser.parse_args().base)
