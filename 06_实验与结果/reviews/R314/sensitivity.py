"""R314. 只读 A 期 15 个名义中心的两份派生表。不导入相机、影像或匹配器。"""
from itertools import combinations
from math import atan2, degrees
import numpy as np


K = tuple(range(-7, 8))
norm = np.linalg.norm
solve = np.linalg.solve


def require(condition, context):
    if not condition:
        raise ValueError(context)


def unit(x):
    length = norm(x)
    require(np.isfinite(length) and length > 1.e-14, "zero direction")
    return x/length


def angle(v, w):
    return degrees(atan2(norm(np.cross(v, w)), v @ w))


def eliminate(matrices):
    """第一眼作锚，另用四行三列的最小二乘及换锚来检错。"""
    j1, j2 = matrices
    a1, p1 = j1[:, :2], j1[:, 2]
    a2, p2 = j2[:, :2], j2[:, 2]
    t = solve(a1.T, a2.T).T
    d = p2 - t @ p1
    require(norm(d) > 1.e-8, "degenerate baseline")
    rev = p1 - a1 @ solve(a2, p2)
    require(norm(d + t @ rev) < 1.e-12, "inverse anchor")
    c = np.eye(2) + t @ t.T
    u = solve(c, d)
    sensitivity = np.sqrt(d @ u)
    w = u / (d @ u)
    m = np.vstack((j1, j2))
    residual = m[:, 2] - m[:, :2] @ np.linalg.lstsq(m[:, :2], m[:, 2], rcond=None)[0]
    require(abs(norm(residual)-sensitivity) < 1.e-12, "projection")
    require(norm(np.linalg.pinv(m)[2] - np.r_[-t.T @ w, w]) < 1.e-12, "dual")
    return t, d, rev, sensitivity, w


def two_balls(t, d):
    """严格凸的一维对偶。用两组零读数世界做原始见证。"""
    n = unit(np.array([-d[1], d[0]]))
    w0 = d/(d @ d)

    def values(x):
        w = w0 + x*n
        a, b = -unit(t.T @ w), unit(w)
        return n @ (b - t @ a), norm(w)+norm(t.T @ w), a, b

    # f(w) >= ||w|| >= |x|. 最优点不可能在这个区间之外。
    end = values(0)[1] + 1
    lo, hi = -end, end
    require(values(lo)[0] < 0 < values(hi)[0], "minimum bracket")
    for _ in range(70):
        mid = (lo+hi)/2
        if values(mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    _, g, a, b = values((lo+hi)/2)
    require(norm(b - t @ a - g*d) < 2.e-13, "primal/dual gap")
    return g, a, b


def circle(ds):
    """二维最小包围圆，产出下界的两点或三点证据。"""
    i, j = max(combinations(range(len(ds)), 2), key=lambda ij: norm(ds[ij[0]]-ds[ij[1]]))
    mid = (ds[i]+ds[j])/2
    radius = norm(ds[i]-ds[j])/2

    def covers(c, r):
        return max(norm(ds-c, axis=1)) <= r + 2.e-13

    if covers(mid, radius):
        return mid, radius, (i, j)
    for ix in combinations(range(len(ds)), 3):
        a, b, c = ds[list(ix)]
        e = np.array([b-a, c-a])
        if abs(np.linalg.det(e)) < 1.e-20:
            continue
        x = solve(2*e, (e**2).sum(axis=1))
        weight = solve(e.T, x)
        if min(*weight, 1-weight.sum()) >= -2.e-12 and covers(x+a, norm(x)):
            return x+a, norm(x), ix
    raise ValueError("no circle witness")


def global_shift(ds, lines, diagnostics):
    """只有 A2 有共用像偏。以 15 个相同高度增量 1 m 和零均形变为探针。"""
    c, r, ix = circle(ds)
    centered = ds-ds.mean(axis=0)
    alpha = ds / np.sum(ds**2, axis=1, keepdims=True)
    i, j = max(combinations(range(len(ds)), 2), key=lambda pair: norm(alpha[pair[0]]-alpha[pair[1]]))
    design = np.column_stack((np.ones(len(lines)), lines-lines.mean()))
    affine = ds - design @ np.linalg.lstsq(design, ds, rcond=None)[0]
    # M 的各列独立，表示各窗自己的高度。Q 消去两个共用像偏。
    m = np.zeros((2*len(ds), len(ds)))
    m[0::2] = np.diag(ds[:, 0])
    m[1::2] = np.diag(ds[:, 1])
    q = np.kron(np.eye(len(ds)) - 1/len(ds), np.eye(2))
    one = np.ones(len(ds))
    basis = np.linalg.qr(one[:, None], mode="complete")[0][:, 1:]
    mc = q @ m @ one
    shape = q @ m @ basis
    fixed = np.linalg.svd(shape, compute_uv=False)
    # 额外敏感度诊断。若公共均高也未知，先投掉剩下的那个方向。
    loose = shape - np.outer(unit(mc), unit(mc) @ shape)
    _, free, vh = np.linalg.svd(loose, full_matrices=False)
    z = basis @ vh[-1]
    if z[0] < 0:
        z *= -1
    mean = -(mc @ shape @ (basis.T @ z)) / (mc @ mc)
    res = q @ m @ (z + mean)
    require(abs(z.sum()) < 1.e-11 and abs(norm(z)-1) < 1.e-11, "shape direction")
    require(abs(norm(res)-free[-1]) < 1.e-10, "mean witness")
    spike = q @ m[:, K.index(0)]
    spike -= unit(mc) * (unit(mc) @ spike)
    witness = {}
    if diagnostics:
        witness = dict(shape_unit=z.tolist(), mean_cancel_m=mean,
                       shape_residual_l2_px=norm(res))
    return dict(circle_k=[K[k] for k in ix], cancel_px=(-c).tolist(), radius_px=r,
                rms_constant_px=norm(centered)/np.sqrt(len(ds)),
                rms_line_px=norm(affine)/np.sqrt(len(ds)), max_line_px=max(norm(affine, axis=1)),
                max_abs_m_per_px=max(norm(alpha, axis=1)), max_rel_k=[K[i], K[j]],
                max_rel_m_per_px=norm(alpha[i]-alpha[j]),
                center_spike_l2_px=norm(spike),
                fixed_mean_sv_px_m=[fixed[-1], fixed[0]],
                free_mean_sv_px_m=[free[-1], free[0]], **witness)


def photo(s, v):
    """一处交点的 ±1% 东坡。固定幂指数时只允许假设间的一个共同材质比例。"""
    normals = np.array([unit(np.array([-p, 0., 1.])) for p in (-.01, .01)])
    inc = normals @ s.T
    em = normals @ v.T
    require(min(inc.min(), em.min()) > 0., "negative response")

    def change(log_f):
        # 先取二眼减一眼，再取 +坡 减 -坡
        return (log_f[1, 1]-log_f[1, 0])-(log_f[0, 1]-log_f[0, 0])

    l, q = change(np.log(inc)), change(np.log(inc+em))
    a = l/q
    require(0 < a < 1 and l*(l-q) < 0, "no cancellation")
    val = inc/(inc+em)**a
    ratio = val[0, 0]/val[1, 0]
    require(norm(val[0] - ratio*val[1]) < 1.e-13, "photometric counterexample")
    return dict(log_L=l, log_LS=l-q, power_cancel=a, rho_plus_over_minus=ratio)



def geometry(vectors, pointing):
    require(tuple(row["k"] for row in vectors) == K, "vector window keys")
    check = pointing["centers_0m"]
    require(tuple(row["k"] for row in check) == K, "pointing window keys")
    rows, fd, xyz, lines = [], [], [], []
    for v, ref in zip(vectors, check, strict=True):
        k = v["k"]
        require(ref["de"] == ref["dn"] == ref["h"] == 0, "reference center")

        def column(key):
            return np.array([item[key] for item in v["views"]], dtype=float)

        j, jf = column("J"), column("J_fd")
        view, sun = column("v"), column("s")
        require(j.shape == jf.shape == (2, 2, 3), "matrix dimensions")
        require(view.shape == sun.shape == (2, 3) and min(sun[:, 0]) > 0, "ENU")
        require(np.max(abs(norm(np.vstack((sun, view)), axis=1)-1)) < 1.e-13, "unit vectors")
        require(abs(angle(*view)-v["convergence"]) < 1.e-10 and
                abs(angle(*sun)-v["solar"]) < 1.e-10, "angles")
        uv = column("uv")
        ref_uv = [[ref[f"u{i}"], ref[f"v{i}"]] for i in (1, 2)]
        require(np.max(abs(uv-ref_uv)) < .001, "cross-source anchor positions")
        lines.append(uv[1, 1])
        t, d, rev, big_d, a = eliminate(j)
        _, df, _, df_stacked, _ = eliminate(jf)
        fd.append(df)
        raw = np.array([ref["dU_dh"], ref["dV_dh"]])
        xyz.append(raw)
        slopes = -solve(j[:, :, :2], j[:, :, 2:]).reshape((2, 2))
        ray_gap = norm(slopes-view[:, :2]/view[:, 2:], axis=1).max()
        q = slopes[0]-slopes[1]
        require(ray_gap < 1.e-7 and norm(j[1, :, :2] @ q - d) < 1.e-12, "ray sign/units")
        g, y1, y2 = two_balls(t, d)
        x = solve(j[0, :, :2], y1-j[0, :, 2]*g)
        require(norm(j[1] @ np.r_[x, g]-y2) < 2.e-12, "two-world witness")
        ls = norm(a)+norm(a @ t)
        require(g <= ls+1.e-13, "two ball optimum vs LS")
        # 以下面积和长度针对当前切平面，单像元是边长 1 px 的正方形。
        h = j[:, :, :2]
        mpp = 1/np.linalg.svd(h, compute_uv=False)
        areas = 1/abs(np.linalg.det(h))
        gate = 1/norm(slopes, axis=1)
        shadow = sun[:, 2]/norm(sun[:, :2], axis=1)
        # 相邻平面的 4 m 周期反例。两眼平移的相位差应为一个整周期。
        period = 4*norm(q)
        require(abs(4*(q @ unit(q))/period-1) < 1.e-14, "period")
        # 补充核验：允许未知反照率时，即使固定纯朗伯仍有一维核。
        n0 = np.array([0., 0., .4])
        n1 = n0 + .02*unit(np.cross(*sun))
        require(norm(sun @ (n0-n1)) < 1.e-14 and min(view @ n1) > 0 and
                min(sun @ n1) > 0 and norm(n1) <= 1, "Lambert ambiguity")
        singular = np.linalg.svd(sun, compute_uv=False)
        # 把 E034 的固定制图轴换回各窗自己的 EN，再与局部核线比较。
        nominal = unit(np.array([.038006218, .786419187]))
        phi = np.radians(-50.8045453)+256*k/1737400.
        step = nominal * np.array([np.cos(phi)/np.cos(np.radians(-50.804545)), 1.])
        transverse = h[1] @ step
        normal = unit(np.array([d[1], -d[0]]))
        rows.append(dict(
            k=k, convergence_deg=angle(*view), sun_deg=angle(*sun),
            phase_gap_deg=angle(sun[1], view[1])-angle(sun[0], view[0]),
            slope_E=q[0], slope_N=q[1], slope_norm=norm(q), ray_gap=ray_gap,
            du=d[0], dv=d[1], fixed1=norm(d), fixed2=norm(rev),
            tau_perp=normal @ transverse, tau_along=unit(d) @ transverse,
            one_px_m=1/norm(d), px_for_50mm=.05*norm(d),
            stacked=big_d, stacked_m_px=1/big_d, two_ls_m_px=ls, two_minimax_m_px=g,
            limit50_px=.025/g, common_ls_m_px=norm(a-a @ t),
            fd_d_gap=norm(df-d), fd_stack_gap=abs(df_stacked-big_d),
            radial_gap=norm(d-raw), fd_radial_gap=norm(df-raw), row_only_m_px=1/abs(d[1]),
            naive_d_gap=norm(d-(j[1, :, 2]-j[0, :, 2])),
            min_m_px=mpp.min(), max_m_px=mpp.max(), area1=areas[0], area2=areas[1],
            slant1=1/view[0, 2], slant2=1/view[1, 2],
            fold1=gate[0], fold2=gate[1], shade=min(shadow), period_m=period,
            sun_cond=singular[0]/singular[1], lambert_angle=angle(n0, n1),
            **photo(sun, view)))
    for r in rows:
        power = rows[7]["power_cancel"]
        r["same_power_log_gap"] = (1-power)*r["log_L"]+power*r["log_LS"]
    arrays = {"J": np.array([[z["du"], z["dv"]] for z in rows]),
              "J_fd": np.array(fd), "radial": np.array(xyz)}
    shared = {key: global_shift(val, np.array(lines), key == "J") for key, val in arrays.items()}
    limits = {key: [min(z[key] for z in rows), max(z[key] for z in rows)]
              for key in rows[0] if key != "k"}
    return rows, dict(limits=limits, shared=shared)


def self_test():
    j = np.array([[[1., 0., 0.], [0., 1., 0.]], [[2., 0., 3.], [0., 1., 0.]]])
    t, d, _, big, _ = eliminate(j)
    require(abs(big-3/np.sqrt(5)) < 1.e-12, "orthogonal residual")
    require(abs(two_balls(t, d)[0]-1) < 1.e-13, "anisotropic support")
    _, r, ix = circle(np.array([[0., 0.], [1., 0.], [.5, np.sqrt(3)/2]]))
    require(abs(r-1/np.sqrt(3)) < 1.e-12 and len(ix) == 3, "three contacts")
    try:
        eliminate(j[[0, 0]])
    except ValueError as exc:
        require("degenerate baseline" in str(exc), "wrong failure")
    else:
        raise ValueError("identical eyes were accepted")
