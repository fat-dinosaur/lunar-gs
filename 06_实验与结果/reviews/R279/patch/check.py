"""R279 固定样本。无参只做人工自检，--sample 才读取授权的旧影像和候选。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
POLAR = ROOT.parent / "dec29-polar/local/polar/run"
PHOTO = ROOT.parent / "dec29-real-init/local/polar_init/run/predictions"
LAB = ROOT.parent / "dec29-lab/local"
POSE = ROOT / "06_实验与结果/records/E042/poses.json"
OUT = ROOT / "local/r279/patch"
DIRS = ("A_30", "A_270", "B_30", "B_270")
# 取 x 向右、y 向下，站 0 为源，站 1 为目标。加载的都是该站左眼。
GRID = np.array([(x, y, 0) for y in range(-3, 4) for x in range(-3, 4)]) * 0.004
GH = np.array([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)]) * np.sqrt(3.0)
W = np.outer([1, 4, 1], [1, 4, 1]).ravel() / 36
# 各自失败，跨层按位姿、模糊、窗支撑、标准差依次拒绝。
DEP0, DEP1, PARTNER, CAP0, CAP1, OUT0, OUT1, BAD0, BAD1, LOW0, LOW1, SING = (
    1 << i for i in range(12)
)
BITS = dict(zip(("depth0", "depth1", "partner", "cap0", "cap1", "out0", "out1",
                 "bad0", "bad1", "low0", "low1", "singular"), (1 << i for i in range(12))))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs(pair):
    require(pair in DIRS, "场景不在本次开发范围")
    eye, lamp = pair.split("_")
    other = ("B" if eye == "A" else "A") + "_" + lamp
    raw_t = json.loads(POSE.read_text(encoding="utf8"))["B"][str(300 - int(lamp))]
    ab = np.array(raw_t["transform"])
    np.testing.assert_allclose(ab[:3, :3].T @ ab[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(-ab[:3, :3].T @ ab[:3, 3], raw_t["center_in_source_m"],
                               atol=1e-12, rtol=0)
    trans = ab if eye == "A" else np.linalg.inv(ab)
    views = []
    for name in (pair, other):
        with np.load(POLAR / "inputs" / (name + ".npz")) as pic:
            if name == pair:
                k, b = pic["K"], float(pic["baseline_m"])
            else:
                np.testing.assert_array_equal(pic["K"], k)
                require(b == float(pic["baseline_m"]), "两相机基线不一致")
            dn, mask = pic["left"], pic["valid_left"]
            require(dn.shape == mask.shape == (1216, 1936) and dn.max() <= 4095,
                    "图像尺寸或灰度不合格")
            views.append((np.sqrt(dn.astype(float) / 4095.0), mask))
    with np.load(POLAR / "predictions" / (pair + ".npz")) as pred:
        s = pred["disparity_px"]
    with np.load(PHOTO / (pair + ".npz")) as pred:
        p = pred["disparity_px"]
    return k, b, trans, views, s, p


def candidates(pair, first, s, p):
    require(pair in DIRS and first in range(80, 1041, 192), "无权限的条带")
    for key, pred in (("sgbm", s), ("photo", p)):
        path = LAB / f"e49/run/{pair}_{key}_{first}/init.npz"
        with np.load(path) as q:
            old = pred[first:first + 96]
            np.testing.assert_array_equal(q["mask"], np.isfinite(old))
            np.testing.assert_array_equal(q["start"], old[q["mask"]])
    y, x = np.nonzero(np.isfinite(s[first + 16:first + 80]))
    y += first + 16
    d = s[y, x].astype(float)
    with np.load(LAB / f"e56/run/{pair}_{first}.npz") as q:
        peaks = q["T"][:, :2, 0]
    require(peaks.shape == (len(y), 2), "T 首维与源解数不符")
    legal = (64 <= peaks) & (peaks <= 367)
    require((legal | (peaks == -1)).all(), "未知的缺失码")
    require((np.abs(np.diff(peaks[legal.all(1)], axis=1)) >= 3).all(), "两峰未分离")
    use = legal & (np.abs(peaks - d[:, None]) > 2)
    t = np.where(use[:, 0], peaks[:, 0], np.where(use[:, 1], peaks[:, 1], np.nan))
    for key, h in (("T", t), ("P", p[y, x].astype(float))):
        idx = np.isfinite(h) & (h > 0) & (abs(h - d) > 2)
        yield key, x[idx], y[idx], d[idx], h[idx]


def world(x, y, disparities, k, b):
    # 光轴深度，故不对光线做单位化。
    ray = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T
    z = k[0, 0] * b / disparities
    return ray[:, None, :] * z[..., None]


def project(w, k, t):
    local = w @ t[:3, :3].T + t[:3, 3]
    pix = local @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return pix[..., :2] / pix[..., 2:], local[..., 2]


def picked(x, y, s, h, k, b, t):
    n = len(x)
    if n <= 96:
        return np.arange(n)
    selected = list(np.arange(64) * (n - 1) // 63)
    diam = [x, -x, -s, -h]
    for dy in (0, 24):
        for d in (s, h):
            xyz = world(x, y, d[:, None], k, b)[:, 0]
            xy, z = project(xyz, k, t)
            v, u = xy[:, 1] + dy, xy[:, 0]
            margin = np.minimum.reduce((abs(u), abs(u - 1935), abs(v), abs(v - 1215)))
            diam.append(np.where(z > 0, margin, np.inf))
    for priority in diam:
        order = np.argsort(priority, kind="stable")[:96]
        fresh = order[~np.isin(order, selected)]
        selected.extend(fresh[:4])
    require(len(set(selected)) == 96, "抽样重复")
    return np.array(selected)


def centers_and_grids(xyz, k, t):
    grids, depths, deriv = [], [], []
    relative = rawdiff = 0.0
    for tf in (np.eye(4), t):
        pts, dep = project(xyz[..., None, :] + GRID, k, tf)
        xy, z = pts[..., 24, :], dep[..., 24]
        jac = k @ tf[:3, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            j = (jac[:2] - xy[..., None] * jac[2]) / z[..., None, None]
        ok = (dep > 0).all(-1)
        if ok.any():
            step = np.minimum(1.0, z[ok]) * 1e-4
            # 极近投影平面时，先移后转会放大两大数相消造成的舍入。
            # 保留直接差分的偏差，另以先转后移稳定地核对。
            def deviation(center, axes, frame):
                num = []
                for axis in axes:
                    delta = step[:, None] * axis
                    hi = project(center + delta, k, frame)[0]
                    lo = project(center - delta, k, frame)[0]
                    num.append((hi - lo) / (2 * step[:, None]))
                err = np.abs(np.stack(num, axis=-1) - j[ok]).max((1, 2))
                return (err / abs(j[ok]).max((1, 2))).max()

            rawdiff = max(rawdiff, deviation(xyz[ok], np.eye(3)[:2], tf))
            center = xyz[ok] @ tf[:3, :3].T + tf[:3, 3]
            relative = max(relative, deviation(center, tf[:3, :2].T, np.eye(4)))
        grids.append(pts)
        depths.append(dep)
        deriv.append(j)
    require(relative < 1e-7, "解析微分与差分不符")
    return (np.stack(grids, axis=2), np.stack(depths, axis=2),
            np.stack(deriv, axis=2), float(relative), float(rawdiff))


def support(j, dep):
    # 站间共同的切面方差下界，单位 m²。取每个逆映射最大伸长率。
    front = np.all(dep > 0, axis=-1)
    ok = front & np.isfinite(j).all((-1, -2))
    clean = np.where(ok[..., None, None], j, np.eye(2))
    smin = np.linalg.svd(clean, compute_uv=False)[..., -1]
    good = ok & (smin > 0)
    c = (0.7 / np.where(good, smin, 1)) ** 2
    c = np.where(good, c, np.nan)
    why = (~front[..., 0]).astype(np.int16) * DEP0 + (~front[..., 1]) * DEP1
    why += (front & ~good).any(-1) * SING
    return c, why


def kernels(j, c, why, method, symmetric):
    reasons = why.copy()
    if method in ("F", "V"):
        if method == "F":
            reasons[(why == 0) & (why[:, ::-1] > 0)] |= PARTNER
            bound = c.max((1, 2), keepdims=True)
        else:
            bound = c.max(2, keepdims=True)
        use = (reasons == 0)[..., None, None, None]
        jj = np.where(use, j, np.eye(2))
        with np.errstate(invalid="ignore"):
            cov = bound[..., None, None] * (jj @ jj.swapaxes(-2, -1)) - 0.49 * np.eye(2)
        cov = np.where(use, cov, 0)
        var, e = np.linalg.eigh(cov)
        require((var[..., 0] >= -1e-11 * np.maximum(1, var[..., 1])).all(),
                "补偿协方差不半正定")
        sigma = np.sqrt(np.maximum(var, 0))
        root = e * sigma[..., None, :]
        if symmetric:
            root = root @ e.swapaxes(-2, -1)
        offsets = GH @ root.swapaxes(-2, -1)
        cap = sigma[..., 1]
        reasons[(cap[..., 0] > 4)] |= CAP0
        reasons[(cap[..., 1] > 4)] |= CAP1
    elif method == "I":
        offsets = np.broadcast_to(GH, c.shape + GH.shape)
        cap = np.ones(c.shape)
    else:
        offsets = np.zeros(c.shape + (1, 2))
        cap = np.zeros(c.shape)
    return offsets, cap, reasons


def interp(view, pos, side):
    """pos 形如 (解数,49,求积点数,2)。无效值仅以占位索引保证不越界。"""
    img, valid = view
    h, w = img.shape
    u, v = pos[..., 0], pos[..., 1]
    inside = (0 <= u) & (u < w - 1) & (0 <= v) & (v < h - 1)
    reason = (~inside.all((1, 2))).astype(np.int16) * (OUT0 if side == 0 else OUT1)
    u = np.where(inside, u, 0)
    v = np.where(inside, v, 0)
    a, b = u.astype(np.int32), v.astype(np.int32)
    fx, fy = u - a, v - b
    values = np.zeros_like(u)
    for i, dx in enumerate((1 - fx, fx)):
        for j, dy in enumerate((1 - fy, fy)):
            bad = inside & ~valid[b + j, a + i]
            reason[bad.any((1, 2))] |= BAD0 if side == 0 else BAD1
            values += img[b + j, a + i] * (dx * dy)
    win = values[..., 0] if pos.shape[2] == 1 else values @ W
    return win, reason


def score(grids, j, c, why, views, method, symmetric=False):
    offsets, cap, reasons = kernels(j, c, why, method, symmetric)
    ok = reasons == 0
    scoremap = np.full(why.shape, np.nan)
    spread = np.full(c.shape, np.nan)
    if not ok.any():
        return scoremap, reasons, cap, spread
    win = []
    hits = np.zeros(ok.sum(), np.int16)
    for i, view in enumerate(views):
        loc = grids[ok][:, i, :, None, :] + offsets[ok][:, i, None, :, :]
        if method == "X" and i == 1:
            loc[..., 1] += 24
        vals, reason = interp(view, loc, i)
        hits |= reason
        win.append(vals - vals.mean(1, keepdims=True))
    use = hits == 0
    sd = np.stack([np.sqrt(np.mean(a * a, axis=1)) for a in win], axis=-1)
    spread[ok] = np.where(use[:, None], sd, np.nan)
    hits[use & (sd[:, 0] < 0.005)] |= LOW0
    hits[use & (sd[:, 1] < 0.005)] |= LOW1
    reasons[ok] = hits
    use = hits == 0
    vals = np.mean(win[0][use] * win[1][use], axis=1) / sd[use].prod(axis=1)
    require((np.abs(vals) <= 1 + 1e-12).all(), "相关值异常")
    scoremap[reasons == 0] = vals
    return scoremap, reasons, np.where((why == 0)[..., None], cap, np.nan), spread



def run_points(x, y, s, h, k, b, trans, views):
    disp = np.column_stack((s, h))
    xyz = world(x, y, disp, k, b)
    grids, depth, j, diff, rawdiff = centers_and_grids(xyz, k, trans)
    center = grids[..., 24, :]
    err = np.max(abs(center[:, :, 0, :] - np.column_stack((x, y))[:, None, :]))
    require(err < 1e-9, "源图反投影闭合失败")
    back, _ = project(xyz @ trans[:3, :3].T + trans[:3, 3], k, np.linalg.inv(trans))
    roundtrip = np.max(abs(back - center[:, :, 0, :]))
    require(roundtrip < 1e-9, "站间逆变换不闭合")
    c, why = support(j, depth)
    result = dict(x=x, y=y, s=s, h=h, xy=center, z=depth[..., 24], J=j, c=c,
                  dJ=diff, dJ_raw=rawdiff, closure=np.maximum(err, roundtrip))
    for key in ("D", "F", "V", "I", "X", "F_sym", "V_sym"):
        vals, reasons, caps, sd = score(grids, j, c, why, views, key[0], "_" in key)
        np.testing.assert_array_equal(np.isfinite(vals), reasons == 0)
        result[key] = vals
        result[key + "_why"] = reasons
        result[key + "_sd"] = sd
        if key in ("F", "V"):
            result[key + "_cap"] = caps
    return result


def synthetic():
    # 两解都在轴上，目标无旋转、后退 1 m，J 的主轴理应为 f/z。
    k = np.array([[1000, 0, 64], [0, 1000, 64], [0, 0, 1.0]])
    t = np.eye(4)
    t[2, 3] = 1
    x = y = np.array([64])
    a, h = np.array([100.]), np.array([50.])
    grids, dep, j, _, _ = centers_and_grids(world(x, y, np.array([[100., 50.]]), k, 0.2), k, t)
    z = np.array([[[2.0, 3.0], [4.0, 5.0]]])
    np.testing.assert_allclose(dep[..., 24], z)
    np.testing.assert_allclose(j, (1000 / z)[..., None, None] * np.eye(2))
    c, r = support(j, dep)
    np.testing.assert_allclose(c, (0.0007 * z) ** 2)
    for method in ("F", "V"):
        maxz = 5 if method == "F" else z.max(2, keepdims=True)
        offsets, _, why = kernels(j, c, r, method, False)
        require(not why.any(), "已知正定核失效")
        cov = (offsets * W[:, None]).swapaxes(-2, -1) @ offsets
        np.testing.assert_allclose(cov, np.eye(2) * (0.49 * ((maxz / z)**2 - 1))[..., None, None],
                                   atol=1e-14)
    xx, yy = np.meshgrid(np.arange(128.), np.arange(128.))
    img = (xx + yy * 2) / 384
    ok = np.ones(img.shape, bool)
    views = ((img, ok), (img, ok))
    out = run_points(x, y, a, h, k, 0.2, t, views)
    for m in ("D", "F", "V", "I", "X", "F_sym", "V_sym"):
        np.testing.assert_allclose(out[m], 1, atol=1e-12, rtol=0)
    bad = ok.copy()
    bad[64, 64] = False
    why = score(grids, j, c, r, (views[0], (img, bad)), "D")[1]
    require((why == BAD1).all(), "坏像元未触发")
    why = score(grids, j, c, r, ((img*0, ok), views[1]), "F")[1]
    require((why == LOW0).all(), "低方差未触发")
    edge = grids.copy()
    edge[:, :, 1, :, 1] += 38
    why = score(edge, j, c, r, views, "X")[1]
    require((why == OUT1).all(), "目标错行越界未触发")
    t[2, 3] = -1.9
    ext = run_points(x, y, a, h, k, 0.2, t, views)
    require(ext["F_why"][0, 0] & CAP1, "过模糊未触发")
    t[2, 3] = -3
    ext = run_points(x, y, a, h, k, 0.2, t, views)
    np.testing.assert_array_equal(ext["F_why"], [[DEP1, PARTNER]])
    require(np.isfinite(ext["D"][0, 1]), "单独可算的相关系数被连带剔除")


def decision(tab):
    delta = tab[:, 1] - tab[:, 0]
    return (delta >= .05).astype(int) - (delta <= -.05).astype(int)


def aggregate(files):
    blocks = []
    fingerprint = hashlib.sha256()
    for path in files:
        fingerprint.update(path.name.encode("ascii"))
        with np.load(path) as q:
            row = {}
            for key in sorted(q.files):
                a = q[key]
                fingerprint.update(str((key, a.shape, a.dtype.str)).encode("ascii"))
                fingerprint.update(a.tobytes())
                row[key] = np.atleast_1d(a)
            blocks.append(row)
    rows = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    result = {"blocks": len(files), "n": len(rows["x"]), "sha256_arrays": fingerprint.hexdigest(),
              "max_rel_jacobian_raw": float(rows["dJ_raw"].max()), "max_rel_jacobian": float(rows["dJ"].max()), "closure_px": float(rows["closure"].max())}
    for key in ("D", "F", "V", "I", "X"):
        why = rows[key + "_why"]
        tab = rows[key]
        valid = np.isfinite(tab)
        both = valid.all(axis=1)
        code, count = np.unique(why, return_counts=True)
        diag = {"both": int(both.sum()), "valid": valid.sum(axis=0).tolist(),
                "why": {str(i): int(n) for i, n in zip(code, count)}}
        if key in ("F", "V"):
            sym = rows[key + "_sym"]
            same = both & np.isfinite(sym).all(axis=1)
            different = (decision(sym) != decision(tab)) & same
            diag["symmetric"] = {
                "both": int(same.sum()), "status_changes": int((np.isfinite(sym) != valid).sum()),
                "max_delta": float(np.nanmax(abs(tab - sym))),
                "decision_changes": int(different.sum())
            }
            if different.any():
                a = int(np.argmax(different))
                for path, part in zip(files, blocks):
                    if a < len(part["x"]):
                        diag["symmetric"]["example"] = {
                            "file": path.name, "y": int(part["y"][a]), "x": int(part["x"][a]),
                            "principal": part[key][a].tolist(), "symmetric": part[key + "_sym"][a].tolist()
                        }
                        break
                    a -= len(part["x"])
        result[key] = diag
    return result


def sample():
    OUT.mkdir(exist_ok=True, parents=True)
    files = []
    for pair in DIRS:
        k, b, t, views, s, p = inputs(pair)
        for first in range(80, 1041, 192):
            for key, x, y, old, alt in candidates(pair, first, s, p):
                idx = picked(x, y, old, alt, k, b, t)
                data = run_points(x[idx], y[idx], old[idx], alt[idx], k, b, t, views)
                path = OUT / f"{pair}_{first}_{key}.npz"
                np.savez_compressed(path, **data)
                files.append(path)
        del views, s, p
    require(len(files) == 48, "源站、条带、灯位或候选池不全")
    print(json.dumps(aggregate(files), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    synthetic()
    if args.sample:
        sample()
    else:
        print("synthetic tests passed")
