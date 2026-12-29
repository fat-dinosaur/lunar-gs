"""R279 几何复算。只用既有影像侧数组，不载入参考层和待核验的 E057 产物。"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
LOG = ROOT / "06_实验与结果" / "records"
OUT = ROOT / "local" / "r279" / "geo"
H, W = 1216, 1936
PAIRS = ("A_30", "A_270", "B_30", "B_270")
STARTS = tuple(range(80, 1100, 192))


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def record(group, filename="predictions.json"):
    return json.loads((LOG / group / filename).read_text(encoding="utf-8"))


def check(path, digest):
    with path.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"签名不符 {path.name}")
    return path


def camera(K, b, transform):
    # 齐次投影 (X,Y,Z,1) -> (Z u, Z v, Z, Z d)，反向亦可齐次作用于 (u,v,1,d)。
    proj = np.zeros((4, 4))
    proj[:3, :3] = K
    proj[3, 3] = K[0, 0] * b
    return proj @ transform @ np.linalg.inv(proj)


def project(M, xyz_d):
    a, b, w, h = M @ xyz_d
    front = w > 0
    divisor = np.where(front, w, 1.)
    return front, a / divisor, b / divisor, (a - h) / divisor, h / divisor


def euclidean(K, b, M, q):
    # 独立轴深路径。目标右图从不同光心直接求坐标。
    u, v, _, d = q
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    z = fx * b / d
    xyz = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z])
    x, y, zt = M[:3, :3] @ xyz + M[:3, 3:4]
    denom = np.where(zt > 0, zt, 1.)
    return zt > 0, x * fx / denom + cx, y * fy / denom + cy, (x - b) * fx / denom + cx, fx * b / denom


def nearest(x):
    return np.floor(x + .5).astype(np.int64)


def bins(residual):
    return np.where(residual < -2, 6, np.where(residual > 2, 8, 7))


def classify(pos, target, valid_left, valid_right, diagnostics=None):
    front, left, line, right, dt = pos
    l, y, r = map(nearest, (left, line, right))
    left_ok = (0 <= l) & (l < W) & (0 <= y) & (y < H)
    inside = front & left_ok & (0 <= r) & (r < W)
    code = np.ones(len(left), dtype=np.uint8)
    code[front] = 2
    code[inside] = 3
    k = np.flatnonzero(inside)
    vl = valid_left[y[k], l[k]]
    vr = valid_right[y[k], r[k]]
    j = k[vl & vr]
    code[j] = 4
    j = j[(l[j] > 0) & (l[j] < W - 1) & (y[j] > 0) & (y[j] < H - 1)]
    views = np.lib.stride_tricks.sliding_window_view(target, (3, 3))
    window = views[y[j] - 1, l[j] - 1]
    spread = np.max(window, axis=(1, 2)) - np.min(window, axis=(1, 2))
    code[j[np.isfinite(spread)]] = 5
    good = j[spread <= 2.]
    residual = np.full(len(front), np.nan)
    residual[good] = dt[good] - target[y[good], l[good]]
    code[good] = bins(residual[good])
    if diagnostics is not None:
        # 只记录相同输入上改变边界解释的敏感性，绝不将其写回判决。
        box = (0 <= left) & (left < W) & (0 <= line) & (line < H) & (0 <= right) & (right < W)
        centers = box & (left <= W-1) & (line <= H-1) & (right <= W-1)
        diagnostics.update({
            "active": len(left),
            "right_only_out": int((front & left_ok & ~inside).sum()),
            "validity_left_only_bad": int((~vl & vr).sum()),
            "validity_right_only_bad": int((vl & ~vr).sum()),
            "validity_both_bad": int((~vl & ~vr).sum()),
            "missing_center": int(np.isnan(target[y[j], l[j]]).sum()),
            "window_out": len(k[vl & vr]) - len(j),
            "missing_neighbors_only": int(((code[j] == 4) & np.isfinite(target[y[j], l[j]])).sum()),
            "spread_eq_2": int((spread == 2.).sum()),
            "residual_eq_2_or_minus2": int((np.abs(residual) == 2).sum()),
            "center_box_disagrees": int((front & (centers != inside)).sum()),
            "center_box_removes_7_8": int(((code >= 7) & ~centers).sum()),
            "half_open_box_disagrees": int((front & (box != inside)).sum()),
            "round_even_diff": int((front & ((np.rint(left) != l) | (np.rint(line) != y) | (np.rint(right) != r))).sum()),
            "right_if_left_rounded_first": int((inside & (nearest(l - dt) != r)).sum()),
            "right_if_left_rounded_out": int((inside & ((nearest(l - dt) < 0) | (nearest(l - dt) >= W))).sum()),
            **{f"g{i}": int(n) for i, n in enumerate(np.bincount(code, minlength=9)) if i},
        })
        need(diagnostics["g3"] == sum(diagnostics[f"validity_{n}_bad"] for n in
             ("left_only", "right_only", "both")), "双目图像缺失分解不闭合")
        need(diagnostics["g4"] == sum(diagnostics[n] for n in
             ("missing_center", "window_out", "missing_neighbors_only")), "邻格缺失分解不闭合")
    return code, residual


def selftest():
    need(nearest(np.array([-.51, -.5, -.49, .5, 1.5, W - .5])).tolist() == [-1, 0, 0, 1, 2, W], "取整")
    r = np.array([np.nextafter(-2., -3.), -2., 2., np.nextafter(2., 3.)])
    need(bins(r).tolist() == [6, 7, 7, 8], "相容边界")
    # 负深、右目出框、右图坏、中心缺、邻格缺、极差、遮、闭区间、冲突、3×3 越界。
    s = np.full((H, W), 100., np.float32)
    a = np.ones_like(s, bool)
    b = a.copy()
    y = np.full(11, 10.)
    u = np.arange(11) * 10. + 180
    d = np.array([100., 201., 100., 100., 100., 100., 97., 98., 102., 103., 100.])
    b[10, 100] = False
    s[10, 210] = s[9, 219] = np.nan
    s[11, 231] = 102.0625
    s[9, 251] = 102.
    y[-1] = 0
    g, residual = classify((np.arange(11) > 0, u, y, u - d, d), s, a, b, Counter())
    need(g.tolist() == [1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 4], "人工状态")
    need(np.array_equal(np.isfinite(residual), g >= 6), "人工残差域")


def read_pair(home, pair, e42, e44):
    old = home / "dec29-polar/local/polar/run"
    photo = home / "dec29-real-init/local/polar_init/run/predictions"
    s = e42["views"][pair]
    p = e44["views"][pair]
    need(p["sgbm_sha256"] == s["prediction_sha256"] and p["input_sha256"] == s["input_sha256"], "来源不一")
    filename = pair + ".npz"
    with np.load(check(old / "inputs" / filename, s["input_sha256"])) as f:
        K, b = f["K"], float(f["baseline_m"])
        need(np.array_equal(K, e42["K"]) and b == e42["baseline_m"], "标定改变")
        valid = f["valid_left"], f["valid_right"]
    with np.load(check(old / "predictions" / filename, s["prediction_sha256"])) as f:
        ds = f["disparity_px"]
    with np.load(check(photo / filename, p["prediction_sha256"])) as f:
        dp = f["disparity_px"]
    need(all(a.shape == (H, W) for a in (ds, dp, *valid)), "画幅")
    need(np.array_equal(np.isfinite(ds), np.isfinite(dp)), "原始 photo 支持不同")
    return ds, dp, valid


def pool(lab, key, start, ds, dp, e49, e56):
    for method, disparity in (("sgbm", ds), ("photo", dp)):
        name = f"{key}_{method}_{start}"
        init = lab / "e49/run" / name / "init.npz"
        with np.load(check(init, e49["blocks"][name]["files"]["init.npz"])) as f:
            strip = disparity[start:start+96]
            mask = f["mask"]
            need(np.array_equal(mask, np.isfinite(strip)), "E049 旧地址")
            need(np.array_equal(f["start"], strip[mask]), "E049 旧视差")
    rows = slice(start + 16, start + 80)
    s = ds[rows].astype(float)
    p = dp[rows].astype(float)
    valid = np.isfinite(s)
    name = f"{key}_{start}"
    descriptor = e56["blocks"][name]
    n = int(valid.sum())
    need(descriptor["key"] == key and descriptor["n"] == n and descriptor["y"] == start, "T 条带")
    with np.load(lab / "e56/run" / (name + ".npz")) as f:
        t = f["T"]  # 仅 T 分量，不使用其他负对照。
    need(t.shape == (n, 4, 5) and t.dtype == np.int32, "T 接口")
    first, separated, full31, second15 = t[:, :, 0].T
    d = s[valid]
    for peak in (first, separated, full31, second15):
        need(np.all((peak == -1) | ((peak >= 64) & (peak <= 367))), "T 搜索外")
    need(np.all((separated < 0) | ((first > 0) & (np.abs(first - separated) >= 3))), "T 未分离")
    need(int(((first > 0) | (separated > 0)).sum()) == descriptor["any_peak"]["T"], "T 总数变动")
    need(np.all((first < 0) | (np.nonzero(valid)[1] >= first + 2)), "T 右图描述子左出界")
    need(np.all((first < 0) | (np.nonzero(valid)[1] < W - 2)), "T 左图描述子右出界")
    a = (first > 0) & (np.abs(first - d) > 2.)
    b = (separated > 0) & (np.abs(separated - d) > 2.)
    pick = np.zeros(s.shape, dtype=np.uint8)
    pick[valid] = np.select([a, b], [1, 2], default=0)
    cand = np.full(s.shape, np.nan)
    cand[valid] = np.select([a, b], [first, separated], default=np.nan)
    p[~(np.abs(p - s) > 2.)] = np.nan
    return {"s": s, "t": cand, "p": p, "pick": pick}, Counter({
        "n": n, "pick_1": int(a.sum()), "pick_2": int((~a & b).sum()),
        "both_eligible": int((a & b).sum()), "no_peak": int((first < 0).sum()),
        "t1_eq_2": int((np.abs(first - d) == 2.).sum()),
        "t2_eq_2": int((np.abs(separated - d) == 2.).sum()),
        "p_eq_2": int((np.abs(dp[rows].astype(float) - s) == 2.).sum())
    })


def evaluate(data, start, K, b, M, target, valid, stats, maxima, witnesses):
    mat = camera(K, b, M)
    alt = camera(K, b, np.linalg.inv(M))
    signatures, monocular = {}, {}
    for kind, col in zip(("0", "t", "p"), ("s", "t", "p")):
        d = data[col]
        finite = np.isfinite(d)
        y, x = np.nonzero(finite)
        q = np.vstack([x, y+start+16, np.ones_like(y), d[finite]])
        pos = project(mat, q)
        control = euclidean(K, b, M, q)
        c = Counter()
        g, residual = classify(pos, target, *valid, diagnostics=c)
        h, res = classify(control, target, *valid)
        need(np.array_equal(g, h), "两种投影判决不一致")
        need(np.array_equal(np.isfinite(res), np.isfinite(residual)), "残差有效域不一致")
        need(np.array_equal(pos[0], control[0]), "前后不一致")
        for tag, a, v in zip(("u", "v", "right", "d"), pos[1:], control[1:]):
            err = np.abs(a[pos[0]] - v[pos[0]]).max(initial=0.)
            maxima[tag] = max(maxima.get(tag, 0.), float(err))
            active_err = np.abs(a[g >= 3] - v[g >= 3]).max(initial=0.)
            maxima["inside_"+tag] = max(maxima.get("inside_"+tag, 0.), float(active_err))
            if tag != "d":
                need(np.array_equal(nearest(a[pos[0]]), nearest(v[pos[0]])), "双眼最近格不一致")
        # 只取消目标右眼入幅与有效这一道，左眼和 S 的其他约束保持。
        mono, _ = classify((*pos[:3], pos[1], pos[4]), target, valid[0], valid[0])
        monocular[col] = np.zeros_like(data["pick"])
        monocular[col][finite] = mono
        c["left_only_extra_7_8"] = int(((mono >= 7) & (g < 7)).sum())
        c["left_only_extra_6"] = int(((mono == 6) & (g != 6)).sum())
        left, line, right, dt = pos[1:]
        for case, where in (("right", (mono >= 7) & (g < 7)),
                            ("near_zero", (g == 2) & (dt > 1.e6)),
                            ("center_box", (g >= 3) & ((left > W - 1) | (line < 0) |
                                            (line > H - 1) | (right < 0)))):
            name = col + "_" + case
            if name not in witnesses and np.any(where):
                i = int(np.flatnonzero(where)[0])
                witnesses[name] = [int(q[0,i]), int(q[1,i]), float(q[3,i]), int(g[i]),
                                   int(mono[i]), *[float(v[i]) for v in pos[1:]]]
        wrong, _ = classify(project(alt, q), target, *valid)
        c["direction_changes"] = int((wrong != g).sum())
        stats[col].update(c)
        code = np.zeros_like(data["pick"])
        code[finite] = g
        raw = np.full(d.shape, np.nan)
        raw[finite] = residual
        data["g"+kind], data["res"+kind] = code, raw
        signatures[col] = [int(v) for v in np.bincount(g, minlength=9)]
        need(np.array_equal(code != 0, finite), "几何分母")
        need(np.array_equal(code >= 6, np.isfinite(raw)), "残差层")
    for col in ("t", "p"):
        g0, g1 = data["g0"], data["g" + col]
        stats[col]["both_comparable"] += int(((g0 >= 7) & (g1 >= 7)).sum())
        stats[col]["switch"] += int(((g0 == 8) & (g1 == 7)).sum())
        s0, s1 = monocular["s"], monocular[col]
        stats[col]["left_only_both"] += int(((s0 >= 7) & (s1 >= 7)).sum())
        stats[col]["left_only_switch"] += int(((s0 == 8) & (s1 == 7)).sum())
        stats[col]["left_only_switch_lost"] += int(((g0 == 8) & (g1 == 7) & ((s0 != 8) | (s1 != 7))).sum())
    return signatures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktrees", type=Path, default=ROOT.parent)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--verify-cache", action="store_true")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        print("OK")
        return
    home = args.worktrees.resolve()
    OUT.mkdir(exist_ok=True, parents=True)
    e42, e44, e49, e56 = map(record, ("E042", "E044", "E049", "E056"))
    poses = record("E042", "poses.json")["B"]
    K = np.array(e42["K"])
    b = float(e42["baseline_m"])
    report = {}
    for pair in PAIRS:
        station, angle = pair.split("_")
        other = ("B" if station == "A" else "A") + "_" + angle
        pose = poses["270" if angle == "30" else "30"]
        M = np.array(pose["transform"])
        R = M[:3, :3]
        need(np.max(np.abs(R.T @ R - np.eye(3))) < 1e-12 and np.linalg.det(R) > 0, "非刚体")
        need(np.max(np.abs(M @ np.r_[pose["center_in_source_m"], 1.] - [0, 0, 0, 1])) < 1e-12, "光心方向")
        if station == "B":
            M = np.linalg.inv(M)
        ds, dp, _ = read_pair(home, pair, e42, e44)
        target, _, valid = read_pair(home, other, e42, e44)
        del _
        stats = {n: Counter() for n in ("pools", "s", "t", "p")}
        maxima, by_strip, witnesses = {}, {}, {}
        for start in STARTS:
            data, counts = pool(home / "dec29-lab/local", pair, start, ds, dp, e49, e56)
            stats["pools"].update(counts)
            by_strip[str(start)] = evaluate(data, start, K, b, M, target, valid, stats, maxima, witnesses)
            file = OUT / f"{pair}_{start}.npz"
            if args.verify_cache:
                with np.load(file) as frozen:
                    need(set(data) == set(frozen.files), "字段不一致")
                    for field, array in data.items():
                        old = frozen[field]
                        need(old.dtype == array.dtype and np.array_equal(old, array, equal_nan=True),
                             f"缓存不一致 {file.name} {field}")
            else:
                np.savez(file, **data)
            del data
        report[pair] = {**stats, "max_diff_px": maxima, "by_strip": by_strip, "examples": witnesses}
        print(pair, stats["pools"]["n"], stats["t"]["switch"], stats["p"]["switch"], maxima, flush=True)
        del ds, dp, target, valid
    (OUT / "geometry.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
