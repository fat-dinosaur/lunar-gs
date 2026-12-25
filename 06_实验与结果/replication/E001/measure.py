"""E001 R1 独立评分。所有交集从成员自身掩膜构造，保留空域与固定分母。"""
from dataclasses import dataclass, field
from itertools import combinations

from inputs import array_sha, np, require

METHOD = dict(A="mean", B="median", C="mode", S="sweep", Z="zero")
GROUPS = (*METHOD, *map("".join, combinations(METHOD, 2)), "ABS", "ABZ", "ABCSZ")


@dataclass
class Scores:
    # 一个案例的多个比较可实际落到同一掩膜，只存一份数值。
    ids: dict = field(default_factory=dict)
    supports: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)

    def domain(self, group):
        return self.supports[self.ids[group]]

    def metric(self, group, code):
        require(code in group, f"{code} 不在 {group} 内")
        return self.values[self.ids[group], code]


def cross(mask):
    out = np.zeros_like(mask)
    out[1:-1, 1:-1] = np.logical_and.reduce((
        mask[1:-1, 1:-1], mask[2:, 1:-1], mask[:-2, 1:-1],
        mask[1:-1, 2:], mask[1:-1, :-2]))
    return out


def slopes(z, step):
    z = z.astype(float, copy=False)
    x = (z[1:-1, 2:] - z[1:-1, :-2]) / (2*step)
    y = (z[2:, 1:-1] - z[:-2, 1:-1]) / (2*step)
    return np.rad2deg(np.arctan(np.hypot(x, y)))


def geometry(cfg, center, diameter):
    n, step, margin = cfg["n"], cfg["gsd_m"], cfg["margin_px"]
    target = np.zeros((n, n), bool)
    target[margin:n-margin, margin:n-margin] = True
    y, x = (np.indices((n, n)) - (n-1)/2) * step
    x -= center[0]
    y -= center[1]
    radius = np.hypot(x, y) / (diameter/2)
    a, b = cfg["rim_band"]
    floor = radius <= cfg["floor_radius_ratio"]
    rim = (radius >= a) & (radius <= b)
    require(not ((floor | rim) & ~target).any(), "坑区超出固定内部格网")
    sectors = np.floor((np.arctan2(y, x) % (2*np.pi)) / (np.pi/4)).astype(int) % 8
    return target, floor, rim, sectors


def depth(z, bottom, edge):
    # 保留存储精度，尤其 float32 两区中位数相减后再转 float。
    return float(np.median(z[edge]) - np.median(z[bottom]))


def support(geo, truth, use, limit):
    target, floor, rim, octant = geo
    bottom, edge = floor & use, rim & use
    grade = cross(use)
    n, ns = int(use.sum()), int(grade.sum())
    total, possible = int(target.sum()), int(cross(target).sum())
    nf, nr = int(bottom.sum()), int(edge.sum())
    tf, tr = int(floor.sum()), int(rim.sum())
    counts = np.bincount(octant[edge], minlength=8)
    reasons = []
    for label, k, full in (("floor", nf, tf), ("rim", nr, tr)):
        if not full:
            reasons.append(label + "_empty_zone")
        elif k < full * limit:
            reasons.append(label + "_low")
    if not tf or not tr:
        strict = "empty_zone"
    elif nf < 0.8*tf or nr < 0.8*tr:
        strict = "low_coverage"
    elif nf < 9 or counts.min() < 3:
        strict = "sparse"
    else:
        strict = "ok"
    ref_ok = np.isfinite(truth)
    full_depth = (depth(truth, floor, rim)
                  if tf and tr and ref_ok[floor | rim].all() else None)
    row = dict(mask_sha256=array_sha(use), slope_sha256=array_sha(grade),
               n_surface=n, surface_total=total, n_reference=int((ref_ok & target).sum()),
               surface_coverage=n/total, surface_status="ok" if n else "empty_surface",
               n_slope=ns, slope_total=possible, slope_coverage=ns/possible,
               slope_status="ok" if ns else "no_valid_cross",
               n_floor=nf, floor_total=tf, n_rim=nr, rim_total=tr,
               depth_status="+".join(reasons) or "ok", strict_status=strict,
               rim_octants="|".join(map(str, counts)),
               truth_full_m=full_depth, truth_m=None if reasons else depth(truth, bottom, edge))
    return row, grade[1:-1, 1:-1], bottom, edge


def assess(cfg, c, center, truth, pred, image_rmse=None):
    """传入各法独立有效高程，NaN 表示无预测。真值仅在此后进入误差计算。"""
    geo = geometry(cfg, center, c.diameter_m)
    target = geo[0]
    require(pred.keys() == METHOD.keys(), "方法列表不符")
    require(all(z.shape == target.shape for z in (truth, *pred.values())), "格网不符")
    valid = {k: np.isfinite(z) for k, z in pred.items()}
    q = target & np.isfinite(truth)
    grade_ref = slopes(truth, cfg["gsd_m"])
    grade_pred = {k: slopes(z, cfg["gsd_m"]) for k, z in pred.items()}
    result = Scores()
    masks = {}
    for group in GROUPS:
        use = q.copy()
        for code in group:
            use &= valid[code]
        # 按实际位图去重，映射仅在当前案例内有效。空集同样有散列。
        key = use.tobytes()
        if key not in masks:
            idx = len(masks) + 1
            info = support(geo, truth, use, cfg["require_region_fraction"])
            masks[key] = (idx, *info)
            result.supports[idx] = dict(case=c.tag, support=idx, **info[0])
        idx, dom, grade, bottom, edge = masks[key]
        result.ids[group] = idx
        for code in group:
            if (idx, code) in result.values:
                continue
            z = pred[code]
            bias = mae = rmse = p95 = angle = boundary = None
            if dom["n_surface"]:
                err = z[use].astype(float) - truth[use]
                bias, mae = float(err.mean()), float(np.abs(err).mean())
                rmse = float(np.sqrt((err**2).mean()))
                p95 = float(np.percentile(np.abs(err), 95))
                if code == "S":
                    sat = cfg["stereo"]["max_abs_m"] - 1e-8
                    boundary = float((np.abs(z[use]) >= sat).mean())
            if dom["n_slope"]:
                angle = float(np.abs(grade_pred[code][grade] - grade_ref[grade]).mean())
            val = signed = loss = None
            if dom["truth_m"] is not None:
                val = depth(z, bottom, edge)
                signed = val - dom["truth_m"]
                loss = abs(signed)
            result.values[idx, code] = dict(
                case=c.tag, support=idx, method=METHOD[code], depth_m=val,
                depth_error_m=signed, depth_ae_m=loss, bias_m=bias, mae_m=mae,
                rmse_m=rmse, p95_abs_m=p95, slope_mae_deg=angle,
                image_rmse=image_rmse if code in "ABC" else None, edge_fraction=boundary)
    return result


def predictions(cfg, c, data):
    """不拟合。从冻结的高斯读出与独立于真值的同版扫描算法构造预测。"""
    from lunargs.sweep import estimate

    w = data["opacity"]
    above = w >= cfg["opacity_threshold"]
    pred = {code: np.where(above, data[METHOD[code]+"_m"], np.nan) for code in "ABC"}
    pred["S"] = estimate(data["images"], cfg["views"][c.views], cfg["gsd_m"], cfg["stereo"])
    pred["Z"] = np.zeros_like(w, dtype=float)
    image_rmse = float(np.sqrt(np.mean((data["fitted"].astype(float) - data["images"])**2)))
    return pred, image_rmse


def diagnose(cfg, c, center, data, pred):
    target, floor, rim, _ = geometry(cfg, center, c.diameter_m)
    w = data["opacity"]
    low = w < cfg["opacity_threshold"]
    ok = target & np.isfinite(pred["B"]) & np.isfinite(pred["C"])
    q = np.percentile(w[target], [0, 5, 50, 95, 100])
    return dict(w_min=float(q[0]), w_p05=float(q[1]), w_p50=float(q[2]),
                w_p95=float(q[3]), w_max=float(q[4]),
                low_w=int((target & low).sum()), floor_low_w=int((floor & low).sum()),
                rim_low_w=int((rim & low).sum()),
                **{f"nonfinite_{k}": int((target & ~low & ~np.isfinite(pred[k])).sum())
                   for k in "ABC"},
                invalid_sweep=int((target & ~np.isfinite(pred["S"])).sum()),
                n_BC=int(ok.sum()), unequal_BC=int((pred["B"][ok] != pred["C"][ok]).sum()))
