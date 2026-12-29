"""R350 · 双侧路径 × 评分时的体散布。两因素各两档，导出始终为正三轴。"""
import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "R342"))
import birth2 as paths
base = paths.base

VARIANCE = {"solid": base.H2, "sheet": 0.0}
MODES = ("paths", "local")


def horizontal(left, right, dl, dr, lo, hi, kernel):
    """先算逐点非线性损失和 p 积分，再对极线平移的三份损失加权。"""
    if kernel not in VARIANCE:
        raise ValueError("未知核")
    var = VARIANCE[kernel]
    # 统一使用 R329 的无散布原始平面。外延也对两臂相同。
    raw = base.projected_planes(left, right, dl, dr, lo-1, hi+1, "sheet")
    prev, cur = next(raw)[1], next(raw)[1]
    for k, nxt in raw:
        side = cv2.add(prev, nxt)
        yield k-1, cv2.addWeighted(cur, 1-var, side, var/2, 0)
        prev, cur = cur, nxt


def slanted(window, d, g2, height):
    """R329 的 q 求积，保留固定斜率分数供独立展开核对。"""
    def rows(j):
        return window[d + j*g2][4+2*j:height-4+2*j:base.STEP]
    outer = cv2.add(rows(-2), rows(2))
    inner = cv2.add(rows(-1), rows(1))
    q = base.QY
    edges = cv2.addWeighted(outer, float(q[0]), inner, float(q[1]), 0)
    return cv2.addWeighted(edges, 1, rows(0), float(q[2]), 0)


def costs(pair, kernel):
    """倾斜在同一视差内竞争，视差始终保留至路径模式选定。"""
    base.check_pair(*pair)
    left, right, ml, mr = pair
    dl, ok_l, tex_l = base.prepare(left, ml, 5)
    dr, ok_r, tex_r = base.prepare(right, mr, 10)
    lo, hi = base.DMIN, min(base.DMAX, left.shape[1]-16)
    shape = (*ok_l.shape, hi-lo+1)
    unary = np.empty(shape, np.float32)
    slope = np.empty(shape, np.int8)
    window = {}
    for k, plane in horizontal(left, right, dl, dr, lo-4, hi+4, kernel):
        window[k] = plane
        d = k-4
        if d < lo:
            continue
        best = np.full(ok_l.shape, np.inf, np.float32)
        angle = np.zeros(ok_l.shape, np.int8)
        for g2 in base.SLOPES2:
            score = slanted(window, d, g2, left.shape[0])
            np.copyto(angle, np.int8(g2), where=score < best)
            np.minimum(score, best, out=best)
        best[:, :d] = np.inf
        best[:, d:][~(ok_l[:, d:] & ok_r[:, :-d])] = np.inf
        unary[:, :, d-lo] = best
        slope[:, :, d-lo] = angle
        del window[d-4]
    return unary, slope, tex_l, tex_r


def initialize(pair, kernel="solid", mode="paths"):
    if mode not in MODES:
        raise ValueError("未知路径模式")
    unary, slope, tl, tr = costs(pair, kernel)
    if mode == "paths":
        unary = paths.aggregate(unary)
    picks, counts = paths.decide(unary, slope, tl, tr)
    field = base.make_field(*pair[:2], picks)
    return field, picks, {"kernel": kernel, "mode": mode, **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("out_npz", type=Path)
    parser.add_argument("--kernel", choices=tuple(VARIANCE), default="solid")
    parser.add_argument("--mode", choices=MODES, default="paths")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.out_npz.suffix.lower() != ".npz" or args.out_npz.exists():
        parser.error("输出须是尚不存在的 .npz 文件")
    field, _, info = initialize(base.load(args.input_npz), args.kernel, args.mode)
    if not info["accepted"]:
        raise ValueError("无可用射线")
    with args.out_npz.open("xb") as dst:
        np.savez(dst, **field)
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
