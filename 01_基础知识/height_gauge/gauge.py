"""有限像平面改正与高程的相消。不需要读取影像、轨道、训练或评估结果。"""
import argparse
from pathlib import Path

import numpy as np

from geometry import A, B, D, G, K, PIDS, disk, emit, fit, measurement, metadata


def geometry_rows():
    rows = {}
    for i, pid in enumerate(PIDS):
        rows[pid] = dict(k=K[i], d=D[i], g_col_line_px_per_m=G[i],
                         g_norm_px_per_m=np.linalg.norm(G[i]))
    return rows


def columns(count):
    # 没有固定参考时，让地面点能在平面内自由移动，行坐标必须保持。
    rows = A[:count, 1, :]
    delta = np.linalg.lstsq(rows[:, :2], -rows[:, 2], rcond=None)[0]
    moves = A[:count] @ np.r_[delta, 1.]
    return dict(horizontal_m=delta, col_line_px=moves,
                rms_line_px=np.sqrt(np.mean(moves[:, 1]**2)))


def images(x, z):
    return np.array([(x + z[:, None] * d) @ b.T for b, d in zip(B, D, strict=True)])


def direct(x, z, dz, count, affine=True):
    before, after = images(x, z), images(x, z + dz)
    res = []
    norms = []
    for u, v in zip(before[1:count], after[1:count], strict=True):
        r, coef = fit(u, v - u, affine)
        res.append(r)
        if affine:
            norms.append(np.linalg.norm(coef[1:], 2))
    return np.concatenate(res), np.array(norms)


def weights(x, z, count):
    before = images(x, z)
    return np.array([np.linalg.norm(G[i]) * np.linalg.norm(fit(before[i], z)[0])
                     for i in range(1, count)])


def test_mode(x, z, c, gamma, count, w):
    dz = x @ c + gamma * z
    res, norms = direct(x, z, dz, count)
    expected = np.linalg.norm(w * (gamma - D[1:count] @ c))
    np.testing.assert_allclose(np.linalg.norm(res), expected, atol=1e-9, rtol=0)
    return dict(tilt=c, scale_delta=gamma, height_span_m=np.ptp(dz),
                depth_change_m=dz[-16:].mean() - dz[0], gradients=norms,
                exact_formula_norm_px=expected, observed=measurement(res))


def profile(x, z, count):
    # 固定 1% 深度缩放，求最省投影残差的倾斜。双景另给最小校正梯度的解。
    w = weights(x, z, count)
    d = D[1:count]
    gamma = .01
    c = np.linalg.lstsq(w[:, None] * d, w * gamma, rcond=None)[0]
    if count == 2:
        c = B[1].T @ G[1] * gamma / np.dot(G[1], G[1])
    scale = test_mode(x, z, c, gamma, count, w)
    centroid = np.average(d, axis=0, weights=w**2)
    centered = (d - centroid) * w[:, None]
    evals, axes = np.linalg.eigh(centered.T @ centered)
    tilt = []
    for axis in (np.eye(2) if count == 2 else axes.T):
        v = .01 * axis
        tilt.append(test_mode(x, z, v, v @ centroid, count, w))
    return dict(cameras=PIDS[:count], weight_px=w, weighted_baseline_center=centroid,
                spectrum_px2=evals, best_scale=scale, tilts=tilt,
                column_shift_free_reference=columns(count))


def depth_certificate(x, z, count, target=.02, budget=.005):
    """任意高度扰动的最小残差与见证。仅对已知中心对应，代价按前向位移定义。"""
    contrast = np.zeros(len(x))
    contrast[-16:] = 1 / 16
    contrast[0] = -1
    design = np.column_stack([np.ones(len(x)), x, z])
    r = contrast - design @ np.linalg.lstsq(design, contrast, rcond=None)[0]
    depth = contrast @ z
    w = weights(x, z, count)
    d = D[1:count]
    coef = np.linalg.lstsq(d * w[:, None], w, rcond=None)[0]
    mu = np.linalg.norm(w * (1 - d @ coef))
    g2 = np.sum(G[1:count]**2)
    if abs(depth) > 1.e-12 and mu < 1.e-10:
        scale = target / depth
        slack = 0.
    else:
        gain = depth**2 / mu**2 if abs(depth) > 1.e-12 else 0.
        slack = target / (r @ r / g2 + gain)
        scale = slack * depth / mu**2 if abs(depth) > 1.e-12 else 0.
    witness = scale * (x @ coef + z) + slack * r / g2
    residuals, grads = direct(x, z, witness, count)
    predicted = np.sqrt(target * slack)
    np.testing.assert_allclose(contrast @ witness, target, atol=1.e-9)
    np.testing.assert_allclose(np.linalg.norm(residuals), predicted, rtol=0, atol=1.e-9)
    floor = np.sqrt(g2) * max(0., abs(target) - budget * abs(depth)) / np.linalg.norm(contrast)
    return dict(depth_m=depth, requested_change_m=target, mu_px=mu, sum_g2=g2,
                contrast_perp2=r @ r, min_norm_px=predicted, gradients=grads,
                witness_scale=scale, witness_span_m=np.ptp(witness),
                gradient_limit=budget, constrained_lower_norm_px=floor,
                residual=measurement(residuals))


def quadratic_bowl(x, z, depth=.10, radius=16.):
    # 从平地出发，构造可被每幅副景的 C² 位移场完全抵消的浅碗。
    dz = z * depth / 2
    before = images(x, z * 0)
    after = images(x, dz)
    out = {}
    for i, pid in enumerate(PIDS[1:], 1):
        inv = np.linalg.inv(B[i])
        points = before[i] @ inv.T
        phi = depth * (np.sum(points**2, axis=1) / radius**2 - 1)
        residual = after[i] - before[i] - phi[:, None] * G[i]
        norm = np.linalg.norm(G[i])
        gradient = 2 * depth * norm * np.linalg.norm(inv, 2) / radius
        curvature = gradient * np.linalg.norm(inv, 2) / radius
        np.testing.assert_allclose(residual, 0., rtol=0, atol=1e-9)
        out[pid] = dict(max_offset_px=depth * norm, max_gradient=gradient,
                        max_second_derivative_per_px=curvature, residual=measurement(residual))
    return out


def render(uv, cov, alpha, color, order):
    # 解析 Gaussian 在整数网格按中心深度次序做前向 alpha 混合。没有裁切小权重。
    pix = np.arange(-46., 47.)
    grid = np.stack(np.meshgrid(pix, pix), axis=-1)
    result, t = np.zeros(grid.shape[:2]), np.ones(grid.shape[:2])
    for j in order:
        offset = grid - uv[j]
        r2 = ((offset @ np.linalg.inv(cov[j])) * offset).sum(axis=-1)
        a = alpha[j] * np.exp(-.5 * r2)
        result += t * a * color[j]
        t *= 1 - a
    return result


def splat(x, z, physical_order=False):
    # 解析反例。构造相机空间修正的逆映射，再同时变换三维中心与协方差。
    gamma = .01
    c = gamma * (B[1].T @ G[1]) / (G[1] @ G[1])
    h = np.eye(3)
    h[2] = np.r_[c, 1 + gamma]
    xyz = np.c_[x, z]
    new_xyz = xyz @ h.T
    factor = np.array([[.93, .0, .0], [.22, 1.24, .0], [.16, .3, .38]])
    seq = np.arange(len(z))
    cov = (factor @ factor.T) * (1 + .3 * np.cos(seq)[:, None, None])
    new_cov = h @ cov @ h.T
    alpha = .55 + .25 * np.cos(seq)
    color = .48 + .25 * np.sin(seq)
    out = {}
    for i in range(2):
        p = np.column_stack([B[i], G[i]])
        m = np.eye(2) + np.outer(G[i], c @ np.linalg.inv(B[i]))
        adjusted = np.linalg.solve(m, p)
        uv, footprint = xyz @ p.T, p @ cov @ p.T
        new_uv, new_footprint = new_xyz @ adjusted.T, adjusted @ new_cov @ adjusted.T
        # 压力试验按局部上轴 z 排序，同高保持输入编号顺序。
        # 另以真实平行视线的轴向坐标排序，p = x - k_1 z。
        axis = np.array([0., 0., 1.])
        if physical_order:
            axis = np.r_[-K[i], 1 + K[0] @ K[i]] / np.linalg.norm(np.r_[-K[i], 1])
        order = np.argsort(-(xyz @ axis), kind="stable")
        native_order = np.argsort(-(new_xyz @ axis), kind="stable")
        original = render(uv, footprint, alpha, color, order)

        def difference(alt_cov, sort=order):
            other = render(new_uv, alt_cov, alpha, color, sort)
            return np.abs(original - other).max()

        out[PIDS[i]] = dict(min_initial_sort_gap_m=np.min(np.diff(np.sort(xyz @ axis))),
                            center_max_px=np.max(np.abs(new_uv - uv)),
                            footprint_max_px2=np.max(np.abs(new_footprint - footprint)),
                            fixed_order_max=difference(new_footprint),
                            fixed_covariance_max=difference(adjusted @ cov @ adjusted.T),
                            resorted_max=difference(new_footprint, native_order),
                            changed_order_slots=int(np.sum(order != native_order)))
    return out


def controlled_splat():
    # 四个坑沿点带有倾斜，以破除等深点排序。深度依旧是环均值减中心。
    x = 1.6 * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    z = x @ np.array([.125, .225])
    z[0] = -2.
    return splat(x, z, physical_order=True)


def run():
    x, z = disk()
    shift, _ = direct(x, z, np.ones_like(z), 4, affine=False)
    unscaled, _ = direct(x, z, .01 * z, 2, affine=False)
    return dict(inputs=metadata(Path(__file__)), numpy=np.__version__, reference=PIDS[0],
                geometry=geometry_rows(), n=len(z), depth_m=2., radius_m=16.,
                common_offset_1m=measurement(shift),
                scale_1pct_without_tilt_translation_fit=measurement(unscaled),
                profiles=[profile(x, z, count) for count in (2, 3, 4)],
                depth_certificate=[depth_certificate(x, h, n)
                                   for h in [z, z * 0] for n in (2, 3, 4)],
                quadratic_flat_to_10cm=quadratic_bowl(x, z), splat=splat(x, z),
                splat_distinct_depths=controlled_splat())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="改写本目录 affine.json")
    args = parser.parse_args()
    emit(run(), "affine.json" if args.save else None)
