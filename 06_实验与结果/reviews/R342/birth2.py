"""R342 在全部体高斯候选上做相对两侧的路径竞争。仅使用 R329 接口。"""
import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "R329"))
import birth as base

P1 = 0.0009
P2 = 0.012
REACH = 3


def message(previous, current):
    """上一步的整条路径代价到达当步各候选的附加代价。沿最后一维比较。"""
    low = previous.min(axis=-1, keepdims=True)
    reset = ~np.isfinite(low)
    low[reset] = 0
    rel = previous - low
    # 远跳的最小代价至多 P2，只需显式比较本标签和 ±1…3。
    out = np.minimum(rel, P2)
    for k in range(1, min(REACH + 1, rel.shape[-1])):
        np.minimum(out[..., k:], rel[..., :-k] + k * P1, out=out[..., k:])
        np.minimum(out[..., :-k], rel[..., k:] + k * P1, out=out[..., :-k])
    inactive = ~np.isfinite(current)
    out[inactive] = np.inf
    offset = out.min(axis=-1, keepdims=True)
    offset[~np.isfinite(offset)] = 0
    out -= offset
    # 无效处清空消息，路径代价仍由原来的 +∞ 封锁。
    out[inactive | reset] = 0
    return out


def aggregate(unary):
    """四条因果路径独立递推，单轴取双侧共同的惩罚。空间维是行和列。"""
    result = unary.copy()
    scratch = np.empty_like(unary)
    for axis in (1, 0):
        c = np.moveaxis(unary, axis, 0)
        ahead = np.moveaxis(scratch, axis, 0)
        total = np.moveaxis(result, axis, 0)
        ahead[0].fill(0)
        path = c[0]
        for i in range(1, len(c)):
            ahead[i] = message(path, c[i])
            path = c[i] + ahead[i]
        path = c[-1]
        for i in range(len(c) - 2, -1, -1):
            back = message(path, c[i])
            total[i] += 0.5 * np.minimum(ahead[i], back)
            path = c[i] + back
        # 端点的另一侧消息为零，所以该轴不增加惩罚。
    return result


def costs(pair):
    """保留每个 d 的最佳正体积形状。此时尚未选深或筛掉任何局部弱峰。"""
    base.check_pair(*pair)
    left, right, ml, mr = pair
    dl, ok_l, tex_l = base.prepare(left, ml, 5)
    dr, ok_r, tex_r = base.prepare(right, mr, 10)
    hi = min(base.DMAX, left.shape[1] - 16)
    shape = (*ok_l.shape, hi - base.DMIN + 1)
    unary = np.empty(shape, np.float32)
    slope = np.empty(shape, np.int8)
    for d, cost, g in base.sweep(left, right, dl, dr, base.DMIN, hi, "solid"):
        cost[:, :d] = np.inf
        cost[:, d:][~(ok_l[:, d:] & ok_r[:, :-d])] = np.inf
        unary[:, :, d-base.DMIN] = cost
        slope[:, :, d-base.DMIN] = g
    return unary, slope, tex_l, tex_r


def decide(energy, slope, tex_l, tex_r):
    """以相同的最终配对能量向左、右中心分别归约。"""
    src = base.Competition(tex_l.shape)
    dst = base.Competition(tex_r.shape)
    reverse = np.full_like(tex_r, np.inf)
    for k in range(energy.shape[-1]):
        d = k + base.DMIN
        plane = np.ascontiguousarray(energy[:, :, k])
        src.update(d, plane, slope[:, :, k])
        reverse.fill(np.inf)
        reverse[:, :-d] = plane[:, d:]
        dst.update(d, reverse)
    return base.select(src, dst, tex_l, tex_r)


def initialize(pair, mode="paths"):
    if mode not in ("paths", "local"):
        raise ValueError("未知模式")
    unary, slope, tex_l, tex_r = costs(pair)
    if mode == "paths":
        unary = aggregate(unary)
    picks, info = decide(unary, slope, tex_l, tex_r)
    field = base.make_field(*pair[:2], picks)
    return field, picks, {"mode": mode, **info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("out_npz", type=Path)
    parser.add_argument("--mode", choices=("paths", "local"), default="paths")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.out_npz.suffix.lower() != ".npz" or args.out_npz.exists():
        parser.error("输出须是尚不存在的 .npz 文件")
    field, _, info = initialize(base.load(args.input_npz), args.mode)
    if not info["accepted"]:
        raise ValueError("无可用射线")
    with args.out_npz.open("xb") as dst:
        np.savez(dst, **field)
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
