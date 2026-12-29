"""R352 · ED-BCP 提议的分块复现。仅第一、二级开关改变导出行。"""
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
import birth2 as prior
base = prior.base

DECAY, P1, P2 = .90, .0009, .012
C_MAX, MARGIN, REGRET, CURVE = .020, .012, .003, .005
BAND = 12


def confidence(c):
    """C 用 +∞ 表示禁用标签。不存在远隔对手时置信为零。"""
    h, w, n = c.shape
    best = c.min(axis=2)
    gamma = np.zeros_like(best)
    labels = np.arange(n, dtype=np.int32)
    for i in range(h):
        k = c[i].argmin(axis=1).astype(np.int32)
        far = np.abs(labels - k[:, None]) >= 4
        second = np.where(far, c[i], np.inf).min(axis=1)
        ok = np.isfinite(second)
        gap = np.subtract(second, best[i], where=ok, out=np.zeros(w, c.dtype))
        gamma[i] = np.clip(gap / MARGIN, 0, 1) * np.clip((C_MAX-best[i])/C_MAX, 0, 1)
    return best, gamma


def advance(cost, minimum, reliability, incoming, weight):
    """从源点发出下一跳。入站消息不能按目的点掩膜再次归零。"""
    valid = np.isfinite(cost)
    rel = np.subtract(cost, minimum[:, None], where=valid, out=np.zeros_like(cost))
    energy = reliability[:, None]*rel + DECAY*incoming
    energy[~valid] = 1e9
    energy -= energy.min(axis=1, keepdims=True)
    send = np.minimum(energy, P2)
    for k in (1, 2, 3):
        np.minimum(send[:, k:], energy[:, :-k]+k*P1, out=send[:, k:])
        np.minimum(send[:, :-k], energy[:, k:]+k*P1, out=send[:, :-k])
    send -= send.min(axis=1, keepdims=True)
    blank = ~np.isfinite(minimum)
    send[blank] = 0
    out_weight = DECAY*np.maximum(reliability, weight)
    out_weight[blank] = 0
    return send, out_weight


def sweep(c, best, gamma, axis, reverse, carry=None):
    """按行或列递推。跨带时返回最后一跳，原样交给相邻带。"""
    x, b, g = (np.moveaxis(a, axis, 0) for a in (c, best, gamma))
    messages = np.empty_like(c)
    weights = np.empty_like(gamma)
    m, w = (np.moveaxis(a, axis, 0) for a in (messages, weights))
    if carry is None:
        carry = np.zeros_like(x[0]), np.zeros_like(g[0])
    order = range(len(x)-1, -1, -1) if reverse else range(len(x))
    for t in order:
        m[t], w[t] = carry
        carry = advance(x[t], b[t], g[t], *carry)
    return messages, weights, carry


def trim(messages, weights):
    """输入为四方向×一行的列×视差。低权路仍参与，按候选分别丢最大值。"""
    active = weights > .05
    # 同分取第一路，顺序为左、右、上、下。
    worst = np.where(active[:, :, None], messages, -1.).argmax(axis=0)
    remove = active.sum(axis=0) >= 3
    use = np.broadcast_to(weights[:, :, None], messages.shape).copy()
    rows = np.flatnonzero(remove)
    if len(rows):
        use[worst[rows], rows[:, None], np.arange(messages.shape[2])] = 0
    total = use.sum(axis=0)
    return (use*messages).sum(axis=0) / np.maximum(total, 1e-8), total


def select_row(raw, minimum, mean, total):
    """后验决定标签，一级门和一级不透明度用该标签的原始证据。"""
    score = raw + mean
    winner = score.argmin(axis=1)
    idx = np.arange(len(winner))
    last = raw.shape[1]-1
    chosen = raw[idx, winner]
    lower = raw[idx, np.maximum(winner-1, 0)]
    upper = raw[idx, np.minimum(winner+1, last)]
    valid = np.isfinite(minimum)
    interior = valid & (winner > 0) & (winner < last) & np.isfinite(lower+upper)
    curvature = np.subtract(.5*(lower+upper), chosen, where=interior,
                            out=np.zeros_like(chosen))
    regret = np.subtract(chosen, minimum, where=valid, out=np.zeros_like(chosen))
    first = valid & (chosen <= C_MAX) & (regret <= REGRET) & (curvature >= CURVE)
    second = valid & ~first & (total[idx, winner] >= .25)
    tier = first.astype(np.uint8) + 2*second.astype(np.uint8)
    # 参考实现的二级常数分支使内部 alpha 为 float64，导出时统一转 float32。
    alpha = np.zeros(chosen.shape, np.float64)
    alpha[second] = .18
    alpha[first] = np.clip(.25 + .70*(1-chosen[first]/C_MAX) *
                           np.clip(curvature[first]/.02, 0, 1), .25, .95)
    return winner, tier, alpha, score


def choose(c, band=BAND, trace=False):
    """实拍只存一个全高方向。小数组可返回完整后验以便逐项复算。"""
    if (c.ndim != 3 or min(c.shape) < 1 or band < 1 or
            c.dtype not in (np.float32, np.float64) or np.isnan(c).any() or c.min() < 0):
        raise ValueError("代价张量或带宽无效")
    h, w, n = c.shape
    best, gamma = confidence(c)
    winner = np.empty((h, w), np.int32)
    tier = np.empty((h, w), np.uint8)
    alpha = np.empty((h, w), np.float64)
    posterior = np.empty_like(c) if trace else None
    top, weight_top, _ = sweep(c, best, gamma, 0, False)
    carry = None
    for end in range(h, 0, -band):
        start = max(0, end-band)
        args = c[start:end], best[start:end], gamma[start:end]
        left, wl, _ = sweep(*args, 1, False)
        right, wr, _ = sweep(*args, 1, True)
        bottom, wb, carry = sweep(*args, 0, True, carry)
        for i in range(start, end):
            j = i-start
            msg = np.stack((left[j], right[j], top[i], bottom[j]))
            weight = np.stack((wl[j], wr[j], weight_top[i], wb[j]))
            winner[i], tier[i], alpha[i], score = select_row(c[i], best[i], *trim(msg, weight))
            if trace:
                posterior[i] = score
        del left, right, bottom
    return winner, tier, alpha, posterior


def anchors(pair):
    raw, slopes, _, _ = prior.costs(pair)
    index, tier, opacity, _ = choose(raw)
    row, u = np.mgrid[:raw.shape[0], 5:raw.shape[1]-5:base.STEP]
    k = index[row, u]
    quality = tier[row, u]
    active = quality > 0
    original = raw[row, u, k]
    if not np.isfinite(original[active]).all():
        raise AssertionError("无效假设进入导出")
    info = {
        "anchors": int(quality.size),
        "tier1": int((quality == 1).sum()),
        "tier2": int((quality == 2).sum()),
        "rejected": int((quality == 0).sum()),
        "tier2_cost_above_gate": int(((quality == 2) & (original > C_MAX)).sum()),
    }
    return {"u": u, "v": 4 + base.STEP*row, "d": k + base.DMIN,
            "slope2": slopes[row, u, k], "tier": quality, "opacity": opacity[row, u]}, info


def export(pair, picks, soft=True):
    keep = (picks["tier"] > 0) if soft else (picks["tier"] == 1)
    if not keep.any():
        raise ValueError("无可出场假设")
    # R329 的构造器固定从 gap 计算 alpha，此处仅复用几何与灰度。
    field = base.make_field(*pair[:2], {**picks, "keep": keep,
                                       "gap": np.zeros_like(picks["opacity"])})
    a = picks["opacity"][keep].astype(np.float32)
    if not np.all(np.isfinite(a) & (a > 0) & (a < 1)):
        raise ValueError("不透明度越界")
    field["alpha"] = a
    return field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("full_npz", type=Path)
    parser.add_argument("hard_npz", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    dest = (args.full_npz, args.hard_npz)
    if (dest[0].resolve() == dest[1].resolve() or
            any(p.exists() or p.suffix.lower() != ".npz" or not p.parent.is_dir() for p in dest)):
        parser.error("两个输出必须是不同的新 .npz 路径")
    pair = base.load(args.input_npz)
    picks, info = anchors(pair)
    full, hard = export(pair, picks), export(pair, picks, soft=False)
    subset = picks["tier"][picks["tier"] > 0] == 1
    for key in full:
        np.testing.assert_array_equal(full[key][subset], hard[key])
    for path, field in zip(dest, (full, hard), strict=True):
        with path.open("xb") as output:
            np.savez(output, **field)
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
