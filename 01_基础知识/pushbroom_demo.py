"""合成推扫双目、误差传播与足迹教学实验。只依赖 NumPy，默认向标准输出写 JSON。"""

import argparse
import json
from pathlib import Path

import numpy as np

H, G, GY, K = 50_000.0, 0.5, 0.6, 0.2  # 高度、横向尺度、行尺度、半交会角正切
R, Y0 = 1_737_400.0, 500.0
SIDES = np.array([1.0, -1.0])  # 第一景相机在负 x 侧
N, SEED = 100_000, 20261226
SLOPE = np.array([0.5, -0.25])
BASELINE = Path(__file__).with_name("pushbroom_demo.json")


def close(actual, expected, atol=1e-9, rtol=0.0):
    if not np.all(np.isfinite(actual)):
        raise ValueError("non-finite result")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)


def stats(errors):
    e = np.asarray(errors)
    if not e.size or not np.isfinite(e).all():
        raise ValueError("empty or invalid error sample")
    return dict(n=e.size, bias_m=e.mean(), mae_m=np.abs(e).mean(),
                rmse_m=np.sqrt(np.mean(e**2)), sd_m=e.std(ddof=0))


def camera_x(y, drift):
    return -SIDES * H * K + np.asarray(drift) * (y / Y0) ** 2


def project(point, drift):
    """从物点出发，用瞬时相机中心和焦距 H/G 做透视投影，再扣除固定列偏移。"""
    x, y, z = point
    if z >= H:
        raise ValueError("point outside forward half-space")
    u = (H / G) * ((x - camera_x(y, drift)) / (H - z) - SIDES * K)
    return np.column_stack((u, [y / GY] * 2)).ravel()


def intersect(pixels, drift):
    """从两行的瞬时中心反投影，求两单位射线最近点中点及间隙。"""
    u, v = pixels.reshape(2, 2).T
    y = GY * v
    centers = np.column_stack((camera_x(y, drift), y, [H, H]))
    rays = np.column_stack((SIDES * K + G * u / H, [0, 0], [-1, -1]))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    system = np.column_stack((rays[0], -rays[1]))
    ranges, _, rank, _ = np.linalg.lstsq(system, centers[1] - centers[0], rcond=None)
    if rank < 2 or np.min(ranges) <= 0:
        raise ValueError("degenerate or backward intersection")
    feet = centers + ranges[:, None] * rays
    return feet.mean(axis=0), np.linalg.norm(feet[0] - feet[1])


def jacobian(k):
    return np.array([[1 / G, 0, k / G], [0, 1 / GY, 0],
                     [1 / G, 0, -k / G], [0, 1 / GY, 0]])


def estimator(a, cov):
    """先白化再解最小二乘。返回将四个像素偏移映射为三维偏移的矩阵。"""
    white = np.linalg.solve(np.linalg.cholesky(cov), np.eye(4))
    w, _, rank, _ = np.linalg.lstsq(white @ a, white, rcond=None)
    if rank < 3:
        raise ValueError("rank < 3")
    return w


def geometry():
    a = jacobian(K)
    w = estimator(a, np.eye(4))
    grid = np.linspace(-500, 500, 5)
    xyz = np.array([[x, y, z] for x in grid for y in grid for z in (-200, 0, 200)])
    result = {}
    for name, drift in {"straight": (0, 0), "common": (0.2, 0.2),
                        "opposite": (0.2, -0.2)}.items():
        # 数值微分核对中心一阶模型。三维网格只用于检查，不参与求导。
        basis = 0.1 * np.eye(3)
        numerical = [(project(d, drift) - project(-d, drift)) / 0.2 for d in basis]
        close(np.array(numerical).T, a)
        pix = np.array([project(p, drift) for p in xyz])
        exact, gaps = zip(*(intersect(pair, drift) for pair in pix))
        max_err = np.linalg.norm(np.array(exact) - xyz, axis=1).max()
        close([max_err, max(gaps)], [0, 0], atol=1e-7)
        dx, dy, dz = (pix @ w.T - xyz).T
        x, y, z = xyz.T
        q1, q2 = np.outer(drift, (y / Y0) ** 2)
        close(dx, (x * z / H - (q1 + q2) / 2) / (1 - z / H))
        close(dy, 0)
        close(dz, (z**2 / H - (q1 - q2) / (2 * K)) / (1 - z / H))
        edge = np.array([0.0, Y0, 0.0])
        res = project(edge, drift) - a @ edge
        shift = w @ res
        result[name] = dict(drift_m=drift, ray_max_3d_m=max_err, ray_max_gap_m=max(gaps),
                            affine_dz=stats(dz), affine_max_abs_dz_m=np.abs(dz).max(),
                            edge_du_px=res[::2].tolist(), edge_dx_m=shift[0],
                            edge_dz_m=shift[2], edge_surface_m=shift[2] - SLOPE @ shift[:2])
    # 即使两景行号有分歧，也能算出中点。间隙是诊断量。
    _, gap = intersect(np.array([0, 0, 0, 1.0]), (0, 0))
    close(gap, GY)
    # 中心像元的光轴深度 H 若误作斜距，月心半径也会随之错误。
    center = np.array([-H * K, 0, R + H])
    ray = np.array([K, 0, -1]) / np.hypot(1, K)
    distance = H * np.hypot(1, K)
    close(np.linalg.norm(center + distance * ray) - R, 0)
    return dict(cases=result, one_row_gap_m=gap, center_slant_m=distance,
                wrong_axial_as_slant_h_m=np.linalg.norm(center + H * ray) - R,
                radial_minus_z_at_1km_m=np.hypot(R, 1000) - R)


def propagation():
    # 观测顺序 (u1,v1,u2,v2)，以 px 为单位。行误差互相独立。
    sd = np.array([0.20, 0.15, 0.12, 0.15])
    bias = np.array([0.30, 0, 0.10, 0])
    rho = 0.6
    cov = np.diag(sd**2)
    cov[0, 2] = cov[2, 0] = rho * sd[0] * sd[2]
    rng = np.random.Generator(np.random.PCG64(SEED))
    errors = rng.standard_normal((N, 4)) @ np.linalg.cholesky(cov).T + bias
    result = dict(sd_px=sd.tolist(), bias_px=bias.tolist(), rho_u=rho, n=N, seed=SEED)
    for name, k in (("nominal", K), ("weak", 0.01)):
        a = jacobian(k)
        w = estimator(a, cov)
        close(w @ a, np.eye(3))
        close(w[2], [G / (2 * k), 0, -G / (2 * k), 0])
        truth = np.array([3.0, -5.0, 7.0])
        obs = a @ truth + errors
        xyz = obs @ w.T
        # 直接在重建的水平位置求参考平面，再与传播预测对照。
        delta = xyz - truth
        surface = xyz[:, 2] - (truth[2] + delta[:, :2] @ SLOPE)
        pred = w @ cov @ w.T
        empirical = np.cov(delta.T, ddof=0)
        scale = np.sqrt(np.outer(np.diag(pred), np.diag(pred)))
        close((empirical - pred) / scale, 0, atol=0.02)
        out = dict(k=k, angle_deg=np.degrees(2 * np.arctan(k)),
                   cov_xz_m2=pred[0, 2], empirical_cov_xz_m2=empirical[0, 2])
        for key, row, observed in (("dz", np.array([0, 0, 1]), delta[:, 2]),
                                   ("surface", np.r_[-SLOPE, 1.0], surface)):
            b = row @ w @ bias
            sigma = np.sqrt(row @ pred @ row)
            rmse = np.hypot(b, sigma)
            sample = stats(observed)
            close(sample["bias_m"], b, atol=5 * sigma / np.sqrt(N))
            close([sample["sd_m"], sample["rmse_m"]], [sigma, rmse], rtol=0.015)
            out[key] = dict(bias_m=b, sd_m=sigma, rmse_m=rmse, sample=sample)
        if name == "nominal":
            out["sd_z_if_rho_zero_m"] = np.hypot(sd[0], sd[2]) * G / (2 * k)
            out["surface_sd_if_diagonal_m"] = np.sqrt(np.r_[SLOPE**2, 1] @ np.diag(pred))
            bad = obs.copy()
            bad[::100, 0] += 4.0
            false_xyz = bad @ w.T
            close((false_xyz - xyz)[::100, 2], 5.0)
            close(bad - false_xyz @ a.T, obs - xyz @ a.T)
            out["blunders"] = dict(count=len(bad[::100]), du1_px=4, extra_dz_m=5,
                                   all_dz=stats(false_xyz[:, 2] - truth[2]))
        result[name] = out
    try:
        estimator(jacobian(0), cov)
    except ValueError as exc:
        if str(exc) != "rank < 3":
            raise
        result["parallel"] = dict(rank=int(np.linalg.matrix_rank(jacobian(0))), valid=False)
    else:
        raise RuntimeError("parallel pair was accepted")
    return result


def pixel_area():
    """第一景无漂移时，对原点附近的像素求射线与斜平面交点。"""
    def hit(uv, slope):
        u, v = uv
        center = np.array([-H * K, GY * v, H])
        ray = np.array([K + G * u / H, 0, -1])
        normal = np.r_[-slope, 1.0]
        if abs(normal @ ray) < 1e-12:
            return None
        t = -(normal @ center) / (normal @ ray)
        return (center + t * ray)[:2] if t > 0 else None

    duv = 0.1 * np.eye(2)
    jac = np.array([(hit(d, SLOPE) - hit(-d, SLOPE)) / 0.2 for d in duv]).T
    area = abs(np.linalg.det(jac))
    close(area, G * GY / abs(1 + K * SLOPE[0]))
    if hit([0, 0], np.array([-1 / K, 0])) is not None:
        raise RuntimeError("grazing ray was accepted")
    return dict(flat_m2=G * GY, slope_horizontal_m2=area, tangent_valid=False)


def footprint():
    # 均匀圆盘。径向 Gauss-Legendre 积分，面积元含 r，方位角用中点。
    radius, nr, nt = 2.5, 4, 2048
    nodes, weights = np.polynomial.legendre.leggauss(nr)
    r = radius * (nodes + 1) / 2
    area = np.repeat(r * weights, nt)  # 归一化平均时常数因子约掉
    phi = 2 * np.pi * (np.arange(nt) + 0.5) / nt
    xy = (r[:, None, None] * np.stack((np.cos(phi), np.sin(phi)), axis=1)).reshape(-1, 2)
    hessian = np.diag([0.16, 0.08])
    plane = xy @ SLOPE
    bowl = plane + 0.5 * ((xy @ hessian) * xy).sum(axis=1)
    half = xy[:, 0] > 0
    analytic = radius**2 * np.trace(hessian) / 8
    flat_mean = np.average(plane, weights=area)
    bowl_mean = np.average(bowl, weights=area)
    half_mean = np.average(plane[half], weights=area[half])
    close([flat_mean, bowl_mean], [0, analytic])
    close(half_mean, SLOPE[0] * 4 * radius / (3 * np.pi), atol=1e-6)
    return dict(radius_m=radius, nr=nr, ntheta=nt, hessian_per_m=hessian.tolist(),
                plane_center_minus_disk_m=-flat_mean, bowl_center_minus_disk_m=-bowl_mean,
                bowl_prediction_m=-analytic, half_area_fraction=area[half].sum() / area.sum(),
                plane_center_minus_right_half_m=-half_mean)


def compare(actual, reference):
    if isinstance(actual, (list, tuple)):
        if len(actual) != len(reference):
            raise ValueError("array length changed")
        for x, y in zip(actual, reference):
            compare(x, y)
    elif isinstance(actual, dict):
        if actual.keys() != reference.keys():
            raise ValueError("schema mismatch")
        for key, val in actual.items():
            compare(val, reference[key])
    elif isinstance(actual, (int, bool)):
        if type(actual) is not type(reference) or actual != reference:
            raise ValueError("count, flag or seed changed")
    else:
        close(actual, reference, atol=1e-8, rtol=1e-7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="核对随附 JSON")
    args = parser.parse_args()
    result = dict(config=dict(H_m=H, g_m_px=G, gy_m_px=GY, k=K, R_m=R,
                              y0_m=Y0, slope=SLOPE.tolist()),
                  geometry=geometry(), propagation=propagation(),
                  pixel_area=pixel_area(), footprint=footprint())
    if args.check:
        compare(result, json.loads(BASELINE.read_text(encoding="utf-8")))
        print("PASS: geometry, propagation, degeneracies, footprint and JSON")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
