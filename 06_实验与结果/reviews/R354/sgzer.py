"""R354 · 从 R352 初场重锁二级根。在当前训练裁片内计算。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import numpy as np

REVIEWS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVIEWS / "R329"))
import birth as b

FB = b.F*b.B
FIELDS = ("xyz", "scale", "quat", "alpha", "gray")
MODES = ("zer", "filter", "global")
Y, X = np.mgrid[-3:4, -3:4].reshape(2, -1)


def take(field, index):
    return {name: field[name][index] for name in FIELDS}


def pixels(xyz):
    x, y, z = xyz.astype(np.float64).T
    return b.F*(x/z)+b.CX, b.F*(y/z)+b.CY, FB/z


def keys(xyz, right=False):
    u, v, d = pixels(xyz)
    col = np.rint(u-d if right else u).astype(np.int64)
    return np.rint(v).astype(np.int64)*4096 + col


def check(field):
    n = len(field["xyz"])
    if not n or set(field) != set(FIELDS):
        raise ValueError("空场或字段不符")
    for k, tail in zip(FIELDS, ((3,), (3,), (4,), (), ()), strict=True):
        a = field[k]
        if a.shape != (n, *tail) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(k)
    if (np.any(field["xyz"][:, 2] <= 0) or np.any(field["scale"] <= 0)
            or not np.allclose(np.linalg.norm(field["quat"], axis=1), 1, atol=1e-6, rtol=0)
            or any(np.any((field[k] < 0) | (field[k] > 1)) for k in ("alpha", "gray"))):
        raise ValueError("椭球参数异常")


def inputs(source, full_path, hard_path):
    lock = json.loads((REVIEWS / "R352" / "results.json").read_text(encoding="utf-8"))
    def read(path, name):
        with open(path, "rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != lock[name]["sha256"]:
                raise ValueError("R352 指纹不符")
            src.seek(0)
            with np.load(src, allow_pickle=False) as z:
                obj = dict(z.items())
        check(obj)
        return obj

    full, hard = read(full_path, "full"), read(hard_path, "hard")
    primary = full["alpha"] >= .25
    for k in FIELDS:
        np.testing.assert_array_equal(full[k][primary], hard[k])
    if len(np.unique(keys(full["xyz"]))) != len(primary):
        raise ValueError("上游左锚重复")
    return b.load(source), hard, take(full, ~primary)


def correlation(pair, u, v, labels, slopes):
    """一批查询 × 候选视差。仅对完整双端插值支撑计算带正则的相关。"""
    left, right, ml, mr = pair
    h, w = left.shape
    if not (np.isfinite(labels).all() and np.isfinite(slopes).all()):
        raise ValueError("非法候选")
    x = np.rint(u).astype(int)[:, None]+X
    y = np.rint(v).astype(int)[:, None]+Y
    whole = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(1)
    iy, ix = y.clip(0, h-1), x.clip(0, w-1)
    whole &= ml[iy, ix].astype(bool).all(1)
    l = left[iy, ix].astype(float)
    l -= l.mean(1, keepdims=True)
    norm_l = (l*l).mean(1) + 1e-4
    tilt = slopes[:, :1]*X + slopes[:, 1:]*Y
    pos = x[:, None, :] - (labels[:, :, None] + tilt[:, None, :])
    lo = np.floor(pos).astype(np.int32)
    part = pos-lo
    eligible = whole[:, None] & (labels >= b.DMIN) & (labels <= b.DMAX)
    eligible &= ((lo >= 0) & (lo+1 < w)).all(2)
    np.clip(lo, 0, w-2, out=lo)
    row = iy[:, None, :]
    eligible &= (mr[row, lo].astype(bool) & mr[row, lo+1].astype(bool)).all(2)
    r = right[row, lo]*(1-part) + right[row, lo+1]*part
    r -= r.mean(2, keepdims=True)
    numerator = (l[:, None, :]*r).mean(2)
    norm = np.sqrt(norm_l[:, None]*((r*r).mean(2)+1e-4))
    rho = numerator/norm
    rho[~eligible] = -np.inf
    return rho


def groups(size, length):
    for i in range(0, size, length):
        yield slice(i, min(size, i+length))


def neighbors(query, support, k, exclude_self=False):
    """分块查询，位置用浮点重投影，去自身按原行号。"""
    a, v = query
    x, y, d = support
    k = min(k, len(d)-int(exclude_self))
    if k < 1:
        raise ValueError("邻域无支撑")
    for s in groups(len(a), 256):
        sq = (a[s, None]-x)**2 + (v[s, None]-y)**2
        if exclude_self:
            sq[np.arange(s.stop-s.start), np.arange(s.start, s.stop)] = np.inf
        ix = np.argpartition(sq, k-1, axis=1)[:, :k]
        sample = d[ix]
        center = np.median(sample, axis=1)
        spread = np.median(abs(sample-center[:, None]), axis=1)
        yield s, ix, center, spread


def scaffold(pair, hard):
    coords = pixels(hard["xyz"])
    u, v, d = coords
    rho = np.empty(len(u))
    keep = np.empty(len(u), bool)
    for s, _, median, mad in neighbors((u, v), coords, 8, True):
        rho[s] = correlation(pair, u[s], v[s], d[s, None], np.zeros((len(u[s]), 2)))[:, 0]
        keep[s] = (rho[s] >= .45) & (abs(d[s]-median) <= np.maximum(10., 3.5*mad))
    return keep, rho


def fit(query, support):
    """局部加权岭回归。列为中心视差、水平方向斜率、垂直方向斜率和半径。"""
    u, v = query
    x, y, d = support
    ans = np.empty((len(u), 4))
    for s, ix, mid, mad in neighbors(query, support, 9):
        du, dv = x[ix]-u[s, None], y[ix]-v[s, None]
        distance = np.sqrt(du*du+dv*dv)
        z = d[ix]
        good = abs(z-mid[:, None]) <= np.maximum(6., 2.5*mad[:, None])
        good[good.sum(1) < 3] = True
        weight = good/(4+distance)
        design = np.stack((np.ones_like(z), du, dv), axis=2)
        transpose = (weight[:, :, None]*design).transpose(0, 2, 1)
        normal = transpose @ design + np.diag([1e-6, .01, .01])
        coef = np.linalg.solve(normal, transpose @ z[:, :, None])[:, :, 0]
        ans[s, 0] = np.clip(coef[:, 0], z.min(1)-6, z.max(1)+6)
        ans[s, 1:3] = np.clip(coef[:, 1:], [-.35, -.60], [.35, .60])
        ans[s, 3] = np.ceil(4+.35*np.median(distance, axis=1)+1.5*mad).clip(8, 28)
    return ans


def peak(grid, score):
    """只在本次搜索域中判断远峰和左右相邻分数。"""
    i = np.arange(len(grid))
    k = score.argmax(1)
    high = score[i, k]
    d = grid[i, k]
    rival = np.where(abs(grid-d[:, None]) >= 3, score, -np.inf).max(1)
    good = (k > 0) & (k < grid.shape[1]-1) & (high >= .65) & np.isfinite(rival)
    ids = i[good]
    good[ids] &= high[ids]-rival[ids] >= .08
    ids = i[good]
    lower, upper = score[ids, k[ids]-1], score[ids, k[ids]+1]
    good[ids] &= np.isfinite(lower) & np.isfinite(upper)
    ids = i[good]
    lower, upper = score[ids, k[ids]-1], score[ids, k[ids]+1]
    shape = high[ids] - (lower+upper)/2
    accept = shape >= .02
    good[ids] = accept
    disparity = d.astype(float)
    disparity[ids[accept]] += np.clip((upper-lower)[accept]/(4*shape[accept]), -.5, .5)
    return disparity, high, good


def search(pair, soft, support, mode, budget=16384):
    if mode not in MODES:
        raise ValueError("未知对照")
    u, v, old = pixels(soft["xyz"])
    size = len(old)
    if mode == "zer":
        info = fit((u, v), support)
        width = 57
    else:
        width = 1 if mode == "filter" else b.DMAX-b.DMIN+1
    selected, strength, accept = old.copy(), np.empty(size), np.empty(size, bool)
    for s in groups(size, max(1, min(512, budget//width))):
        count = s.stop-s.start
        sl = np.zeros((count, 2))
        if mode == "zer":
            sl = info[s, 1:3]
            grid = np.rint(info[s, :1])+np.arange(-28, 29)
        elif mode == "filter":
            grid = old[s, None]
        else:
            grid = np.broadcast_to(np.arange(b.DMIN, b.DMAX+1, dtype=float), (count, width))
        score = correlation(pair, u[s], v[s], grid, sl)
        if mode == "filter":
            strength[s] = score[:, 0]
            accept[s] = strength[s] >= .65
        else:
            if mode == "zer":
                score[abs(np.arange(-28, 29)) > info[s, 3:4]] = -np.inf
            selected[s], strength[s], accept[s] = peak(grid, score)
    return selected, strength, accept


def retarget(soft, disparity, strength, left):
    u, v, _ = pixels(soft["xyz"])
    ratio = ((FB/disparity)/soft["xyz"][:, 2]).astype(np.float32)[:, None]
    return {"xyz": soft["xyz"]*ratio, "scale": soft["scale"]*ratio,
            "quat": soft["quat"].copy(),
            "alpha": np.clip(.45+.40*(strength-.65)/.35, .45, .85).astype("f"),
            "gray": left[np.rint(v).astype(int), np.rint(u).astype(int)].astype("f")}


def unique_right(xyz, quality):
    order = np.argsort(-quality, kind="stable")
    _, first = np.unique(keys(xyz[order], right=True), return_index=True)
    return np.sort(order[first])


def run(pair, hard, soft, mode="zer", budget=16384):
    hm, hr = scaffold(pair, hard)
    h = take(hard, hm)
    if mode == "zer" and not hm.any():
        raise ValueError("没有有效一级支架")
    d, r, sm = search(pair, soft, pixels(h["xyz"]), mode, budget)
    s = retarget(take(soft, sm), d[sm], r[sm], pair[0])
    combined = {k: np.concatenate((h[k], s[k])) for k in FIELDS}
    kept = unique_right(combined["xyz"], np.r_[hr[hm]+.05, r[sm]])
    out = take(combined, kept)
    check(out)
    nh = int(hm.sum())
    hids = np.flatnonzero(hm)[kept[kept < nh]]
    sids = np.flatnonzero(sm)[kept[kept >= nh]-nh]
    changed = abs(d[sids]-pixels(soft["xyz"][sids])[2])
    stats = dict(hard_input=len(hm), hard_valid=nh, soft_input=len(sm),
                 soft_valid=int(sm.sum()), removed=int(nh+sm.sum()-len(kept)),
                 hard_final=len(hids), soft_final=len(sids), total=len(kept),
                 soft_shift_ge4=int((changed >= 4).sum()))
    return out, stats, (hids, sids, d[sids], r[sids])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("input_npz", "full", "hard", "out_dir"):
        p.add_argument(arg, type=Path)
    p.add_argument("--mode", choices=(*MODES, "all"), default="all")
    a = p.parse_args()
    modes = MODES if a.mode == "all" else (a.mode,)
    todo = {m: a.out_dir / f"R354_{m}.npz" for m in modes}
    if not a.out_dir.is_dir() or any(f.exists() for f in todo.values()):
        p.error("请指定已存在的目录，输出文件不能重名")
    pair, hard, soft = inputs(a.input_npz, a.full, a.hard)
    for mode, dest in todo.items():
        field, info, _ = run(pair, hard, soft, mode)
        for right in (False, True):
            if len(np.unique(keys(field["xyz"], right))) != info["total"]:
                raise ValueError("重复像点")
        with dest.open("xb") as f:
            np.savez(f, **field)
        print(json.dumps({mode: info}), flush=True)


if __name__ == "__main__":
    main()
