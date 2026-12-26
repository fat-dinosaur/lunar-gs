"""只对已读 25 块施加配对下采样、预测格面积平均及同幅反向对照。"""
from inputs import np, require, sha
import terrain

METHODS = ("zero", "constant", "plane", "robust", "sweep", "init", "refined", "wrong_rows")
NAMES = (*METHODS, "opposite")
VARIANTS = ("points", "mean_A", "mean_pred", "mean_both")
K = (1, 2, 3, 4)


def kernel(x, width):
    """积分单位三角基函数，宽度以 0.6 m 为单位。"""
    def integral(t):
        p = np.clip(t, -1, 1)
        return np.where(p <= 0, (p+1)**2/2, 1-(1-p)**2/2)
    require(width > 0 and np.all((x >= width/2) & (x <= 63-width/2)), "积分窗越界")
    t = x[:, None] - np.arange(64)
    weights = (integral(t+width/2)-integral(t-width/2))/width
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=2e-14, rtol=0)
    return weights


def area(z, loc, metres):
    wx, wy = (kernel(axis, metres/.6) for axis in loc)
    bad = np.einsum("ij,jk,ik->i", wy > 0, ~np.isfinite(z), wx > 0)
    values = np.einsum("ij,jk,ik->i", wy, np.nan_to_num(z), wx, optimize=True)
    return np.where(bad, np.nan, values)


def blocks(raster, k):
    # 末两维按 A 的原生零基行列排列。滑窗穷举相位，块对内两块不重叠。
    w = np.lib.stride_tricks.sliding_window_view(raster, (k, k), axis=(1, 2))
    pairs = []
    for delta in (w[:, :, k:] - w[:, :, :-k], w[:, k:] - w[:, :-k]):
        good = np.isfinite(delta).all(axis=(0, 3, 4))
        pairs.append(delta[:, good].reshape(len(raster), -1, k*k))
    return np.concatenate(pairs, axis=1), tuple(p.shape[1] for p in pairs)


def losses(delta):
    a, pred = delta[0], delta[1:]
    ma, mp = a.mean(axis=-1, keepdims=True), pred.mean(axis=-1, keepdims=True)
    combinations = ((a, pred), (ma, pred), (a, mp), (ma, mp))
    errors = np.stack([abs(p-r).mean((1, 2)) for r,p in combinations], axis=1)
    require(np.all(errors[:, 3:4] <= errors[:, :3]+1e-12), "违反绝对值凸性")
    return errors, [float(abs(r).mean()) for r,p in combinations]


def collect(d, site, arrays, log, refrows):
    proj, check = log["projection"], log["terrain"]
    rc, base, step, up = terrain.geometry(d, site, proj["phi"], proj["shear"])
    require(sha(rc.astype("<i4").tobytes()) == check["addresses"], "旧地址不符")
    ref, code = terrain.samples(d.root/"local/a11", rc)
    require(sha(ref.tobytes()+code.tobytes()) == check["sample_hash"], "原生样本已改变")
    keep = np.isin(code, d.cfg["quality"])
    require(keep.sum() == check["qualified"] >= 30 and np.isfinite(ref[keep]).all(), "质量")
    east_south = terrain.links(rc)
    h, filters, boxes = [], [], {}
    joint = keep.copy()
    for m in METHODS:
        raw = arrays[m]
        old = refrows[site,"own",m]
        radial = terrain.intersect(raw, base, step, up, d.radius)
        require(np.all(np.isfinite(radial[keep])) and keep.sum() == old["n_common"], "非完整支持")
        h.append(radial)
        local = (radial[keep]+1737400)*up[keep] - d.radius
        pos = base[:,keep] + step[:,keep]*local
        boxes[m] = {0: radial}
        for metres in (2, 4):
            estimate = radial.copy()
            smooth = area(raw, pos, metres)
            estimate[keep] = (d.radius+smooth)/up[keep] - 1737400
            boxes[m][metres] = estimate
            joint &= np.isfinite(estimate)
    require(joint.sum() >= 30, "积分共同有效点不足")
    for m, sets in boxes.items():
        old = refrows[site,"own",m]
        row = dict(site=site, method=m, full_n=old["n_common"], full_edges=old["n_edges"],
                   full_point=old["increment_mae_m"], n=int(joint.sum()))
        for metres, estimate in sets.items():
            metrics = terrain.measure(estimate-ref, joint, east_south)
            require(metrics["edges"] >= 30, "积分共同边不足")
            row["edges"] = metrics["edges"]
            row[f"missing_{metres}"] = int((keep & ~np.isfinite(estimate)).sum())
            row[f"width_{metres}_m"] = metrics["edge_mae_m"]
        filters.append(row)
    h.append(-h[METHODS.index("plane")])
    i, j = (rc-rc.min(axis=0)).T
    terrain_stack = np.full((1+len(h), i.max()+1, j.max()+1), np.nan)
    terrain_stack[:, i[keep], j[keep]] = np.vstack([ref,*h])[:,keep]
    rows = []
    for k in K:
        delta, (e,s) = blocks(terrain_stack, k)
        use = min(e,s) > 0
        if use:
            scores, flat = losses(delta)
            pair = (scores[NAMES.index("plane")] + scores[-1])/2
            require(np.all(pair >= np.array(flat)-1e-12), "方向对半的损失低于零高差")
        if k == 1:
            require(use and e+s == filters[0]["full_edges"], "k=1 邻边")
            np.testing.assert_allclose(scores[:-1,0], [v["full_point"] for v in filters],
                                       atol=1e-10, rtol=0)
        for idx, method in enumerate((*NAMES, "zero_increment")):
            v = scores[idx] if use and idx < len(h) else (flat if use else [None]*4)
            rows.append(dict(site=site, k=k, spacing_m=2*k, east=e, south=s,
                             pairs=e+s, under30=int(e+s<30), used=int(use), method=method,
                             **dict(zip(VARIANTS, v, strict=True))))
    return rows, filters


def summaries(rows, filters):
    scales, direction, prefilter = [], [], []
    usable = {k: {v["site"] for v in rows if v["used"] and v["k"] == k} for k in K}
    groups = {"all": usable[1], "no_g13": usable[1]-{"g13"},
              "balanced": set.intersection(*usable.values())}
    for label, sites in groups.items():
        for k in K:
            keys = sorted(sites & usable[k])
            pool = {(v["site"],v["method"]): v for v in rows if v["k"] == k and v["used"]}
            require(keys, "无完整地块")
            common = dict(group=label, k=k, spacing_m=2*k, sites=len(keys),
                          pairs=sum(pool[s,"plane"]["pairs"] for s in keys),
                          under30=sum(pool[s,"plane"]["under30"] for s in keys))
            results = {}
            for m in (*NAMES, "zero_increment"):
                x = np.array([[pool[s,m][v] for s in keys] for v in VARIANTS])
                results[m] = x
                mean = dict(zip(VARIANTS, x.mean(axis=1), strict=True))
                scales.append(dict(**common, method=m, **mean,
                                   **{key+"_per_m":v/(2*k) for key,v in mean.items()}))
            for i,v in enumerate(VARIANTS):
                plane, opposite, flat = (results[m][i] for m in ("plane","opposite","zero_increment"))
                diff = plane-opposite
                direction.append(dict(**common, variant=v, plane=plane.mean(), opposite=opposite.mean(),
                                      zero_increment=flat.mean(), half=((plane+opposite)/2).mean(),
                                      smaller=int((diff<0).sum()), tied=int((diff==0).sum()),
                                      larger=int((diff>0).sum()), below_flat=int((plane<flat).sum())))
        for m in METHODS:
            sample = [r for r in filters if r["method"] == m and r["site"] in sites]
            values = np.array([[r[f"width_{w}_m"] for r in sample] for w in (0, 2, 4)])
            prefilter.append(dict(group=label, sites=len(sample), method=m, point=values[0].mean(),
                                  box2=values[1].mean(), box4=values[2].mean(),
                                  lower2=int((values[1]<values[0]).sum()),
                                  lower4=int((values[2]<values[0]).sum())))
    return scales, direction, prefilter, {k: sorted(usable[1]-v) for k,v in usable.items()}
