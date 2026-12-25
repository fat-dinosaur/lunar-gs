"""从预测曲面独立判遮挡，再分别在原生灰度窗与整正图上取样。"""
import sys
from inputs import HERE, np, require, sha

sys.path.insert(0, str(HERE.parents[2] / "05_算法代码/src"))
from lunargs.visibility import stereo_visibility

R, C = np.mgrid[12:52, 12:52]
N = 64


def bilinear(im, col, row):
    c = np.floor(col).astype(int)
    r = np.floor(row).astype(int)
    require(((c >= 0) & (c+1 < im.shape[1]) & (r >= 0) & (r+1 < im.shape[0])).all(),
            "双线性采样越界")
    left = im[r, c] + (row-r)*(im[r+1, c]-im[r, c])
    right = im[r, c+1] + (row-r)*(im[r+1, c+1]-im[r, c+1])
    return left + (col-c)*(right-left)


def ray_test(z, angle):
    # 每行顺相机方向检查地面折线减射线高度的符号。与按投影列排序的实现交叉。
    sign = 1 if angle > 0 else -1
    heights = z[12:52, ::sign]
    target = heights[:, 12:52]
    i = np.arange(12, 52)[:, None]
    j = np.arange(N)
    slope = .6 / abs(np.tan(angle))
    difference = heights[:, None, :] - target[:, :, None] - slope*(j-i)
    a, b = difference[:, :, :-1], difference[:, :, 1:]
    front = (j[:-1] > i) & (((a <= 0) & (b >= 0)) | ((a >= 0) & (b <= 0)))
    aligned = (j[:-1] == i) & (b == 0)
    blocked = (front | aligned).any(axis=-1) & np.isfinite(target)
    # 离开已知区前可能达到的最大横距。最后一个已知端点恰在上界时不多算一条边。
    span = (12-target)/slope
    missing = ~np.isfinite(heights[:, 1:]) | ~np.isfinite(heights[:, :-1])
    gap = (missing[:, None, :] & (j[:-1] >= i) & ((j[:-1]-i) < span[:, :, None])).any(-1)
    border = span > 63-i.ravel()
    clear = ~blocked & np.isfinite(target)
    return tuple(v[:, ::sign] for v in (blocked, gap & clear, border & clear))


def geometry(z, angles):
    ref = stereo_visibility(z, np.rad2deg(angles), .6, margin_px=12, z_max_m=12)
    known = np.isfinite(z[R, C])
    calls, details = [], []
    for view, theta in enumerate(angles):
        u = 31.5+(C-31.5)*np.cos(theta)-np.sin(theta)*z[R, C]/.6
        require(np.all((u[known] >= 0) & (u[known] < 63)), "越过整正采样边界")
        occ, gap, edge = ray_test(z, theta)
        du = np.diff(u, axis=1)
        for mask, check in ((occ, ref.occluded), (gap, ref.unknown_gap), (edge, ref.unknown_edge)):
            np.testing.assert_array_equal(mask, check[view, 12:52, 12:52])
        np.testing.assert_array_equal(du <= 0, ref.folded_edges[view, 12:52, 12:51])
        calls.append((np.where(known, u, 31.5), occ, gap | edge))
        details.append(dict(edges=int(np.isfinite(du).sum()), reversals=int((du <= 0).sum()),
                            hidden=int(occ.sum()), gap=int(gap.sum()), border=int(edge.sum())))
    visible = known & ~calls[0][1] & ~calls[1][1]
    supported = visible & ~calls[0][2] & ~calls[1][2]
    masks = dict(sampleable=known, visible=visible, supported=supported)
    info = dict(views=details, counts={k: int(m.sum()) for k, m in masks.items()},
                endpoint=int((abs(z[R, C]) >= 12-1e-8).sum()),
                masks=sha(b"".join(m.tobytes() for m in masks.values())))
    return masks, [c[0] for c in calls], info


def sample(cams, images, cols, mirror):
    raw, rectified = [], []
    for i, (cam, u) in enumerate(zip(cams, cols)):
        # 只在第二景的整正行上镜像。先镜像，再逆变换到原生行列，原生窗本身不翻转。
        v = 63-R if mirror and i == 1 else R
        offset = np.array([u-31.5, v-31.5]).reshape(2, -1)
        sl = (cam["jac"] @ offset + cam["b"][:, None]).reshape(2, *R.shape)
        raw.append(cam["gain"]*bilinear(cam["raw"], *sl)+cam["bias"])
        rectified.append(bilinear(images[i].astype(float), u, v))
    return np.stack([raw, np.clip(raw, 0, 1), rectified])


def metrics(values, mask):
    n = int(mask.sum())
    raw = values[0, :, mask]
    count = int(((raw < 0) | (raw > 1)).any(axis=1).sum())
    out = dict(n=n, clipped_any=count)
    for k, pair in zip(("raw", "clip", "rect"), values):
        left, right = pair[:, mask]
        mae = corr = None
        if n >= 100:
            mae = float(abs(left-right).mean())
            x, y = left-left.mean(), right-right.mean()
            norm = np.sqrt((x*x).sum()*(y*y).sum())
            if norm:
                corr = float((x*y).sum()/norm)
        out[k+"_mae"] = mae
        out[k+"_r"] = corr
    return out


def score(site, pred, angles, images, cams, groups):
    areas, samples, detail = {}, {}, {}
    for name, z in pred.items():
        areas[name], cols, detail[name] = geometry(z, angles)
        samples[name] = sample(cams, images, cols, name == "wrong_rows")
        if name == "wrong_rows":
            samples["wrong_true"] = sample(cams, images, cols, False)
            np.testing.assert_array_equal(samples[name][:, 0], samples["wrong_true"][:, 0])
            require(np.all(R != 63-R), "镜像出现固定行")
    rows = []
    for group, names in groups.items():
        for level in ("sampleable", "visible", "supported"):
            mask = np.logical_and.reduce([areas[k][level] for k in names])
            for key in (*names, *(["wrong_true"] if "wrong_rows" in names else [])):
                rows.append(dict(site=site, group=group, level=level, method=key,
                                 **metrics(samples[key], mask)))
    return rows, detail
