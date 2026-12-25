"""合成物点在固定 GRAIL 推扫模型下的数值检查，不读影像或实测高程。"""
import numpy as np

if __package__:
    from . import camera
else:
    import camera

RADII = [16, 32, 64, 128, 256]
RINGS = list(range(8, 65, 8)) + list(range(80, 129, 16)) + list(range(160, 257, 32))
AZIMUTHS = 48
MAX_Z = 12
HEIGHTS = np.arange(-MAX_Z, MAX_Z+1)
TRAIN_FRACTIONS = [0.43, 0.73, 0.97]


def grid(radii, angles, levels):
    return np.array([[r*np.cos(a), r*np.sin(a), z]
                     for r in radii for a in angles for z in levels])


def fitting_grid(radius):
    return grid(np.array(TRAIN_FRACTIONS) * radius, 2*np.pi*(np.arange(16)+0.25)/16,
                (-11.5, 0, 11.5))


def test_grid():
    return np.vstack([grid([0.], [0.], HEIGHTS),
                      grid(RINGS, 2*np.pi*np.arange(AZIMUTHS)/AZIMUTHS, HEIGHTS)])


def reference(c, xyz, model):
    points = np.array(model["origin_m"]) + xyz @ np.asarray(model["axes"]).T
    uv = np.array([c.project(p) for p in points])
    if not np.isfinite(uv).all():
        raise ValueError(c.pid + " non-finite projection")
    np.testing.assert_array_equal(camera.inside(c.pid, uv, model), [c.inside(*p) for p in uv])
    return uv


def fit_quadratic(c, model, radius):
    """只拟合二次余项，中心常量、一次项固定。按列归一化改善条件数。"""
    xyz = fitting_grid(radius)
    delta = reference(c, xyz, model) - camera.project(c.pid, xyz, model)
    design = camera.features(xyz)
    scale = np.linalg.norm(design, axis=0)
    q, _, rank, _ = np.linalg.lstsq(design / scale, delta, rcond=None)
    if rank != 6:
        raise ValueError("rank-deficient quadratic fit")
    return (q.T / scale).tolist()


def pair_geometry(pids, model, cams):
    """有效基高比由固定像素的水平位移求出，并以瞬时相机中心复核。"""
    slopes, centers, aa = [], [], []
    for pid in pids:
        b, a = camera.params(pid, model)
        center, _ = cams[pid].pose(b[1])
        center = (center - model["origin_m"]) @ np.asarray(model["axes"])
        slope = -np.linalg.solve(a[:, :2], a[:, 2])
        np.testing.assert_allclose(slope, center[:2] / center[2], atol=2e-8, rtol=0)
        slopes.append(slope)
        centers.append(center)
        aa.append(a)
    angle = np.arctan2(np.linalg.norm(np.cross(*centers)), centers[0] @ centers[1])
    stack = np.vstack(aa)
    if np.linalg.matrix_rank(stack) != 3:
        raise ValueError("rank-deficient camera pair")
    w = np.linalg.pinv(stack)[2]
    return dict(pids=pids, convergence_deg=np.degrees(angle),
                baseline_3d_m=np.linalg.norm(centers[0]-centers[1]),
                centers_esu_m=np.array(centers).tolist(),
                fixed_pixel_dxy_dz=np.array(slopes).tolist(),
                effective_BH=np.linalg.norm(slopes[0] - slopes[1]),
                z_row_m_px=w.tolist(), iid_z_gain_m_px=np.linalg.norm(w),
                worst_z_gain_m_px=np.linalg.norm(w[:2]) + np.linalg.norm(w[2:]), checks={})


def invert_pair(uv, pids, model, radius=None):
    """以精确模型的像素为输入求近似模型的物点，等权像素最小二乘，无真值初值。"""
    bb, aa = zip(*(camera.params(pid, model) for pid in pids))
    rhs = uv - np.concatenate(bb)
    a = np.vstack(aa)
    xyz = np.linalg.lstsq(a, rhs.T, rcond=None)[0].T
    if radius is None:
        return xyz
    q = np.vstack([camera.correction(pid, radius, model) for pid in pids])
    for _ in range(8):
        x, y, z = xyz.T
        # [xx, xy, yy, xz, yz, zz] 对 x,y,z 的偏导
        zero = np.zeros_like(x)
        deriv = np.stack([[2*x, y, zero, z, zero, zero],
                          [zero, x, 2*y, zero, z, zero],
                          [zero, zero, zero, x, y, 2*z]], axis=0).transpose(2, 1, 0)
        jac = a + q @ deriv
        residual = rhs - xyz @ a.T - camera.features(xyz) @ q.T
        step = (np.linalg.pinv(jac) @ residual[..., None])[..., 0]
        xyz += step
        if np.max(np.abs(step)) < 1e-9:
            return xyz
    raise ArithmeticError("pair inversion did not converge")


def maxima_by_z(xyz, values):
    # test_grid 将 z 置于最内层循环，筛选半径不改变其顺序。
    if not (xyz[:, 2].reshape(-1, len(HEIGHTS)) == HEIGHTS).all():
        raise ValueError("unexpected height grid")
    return values.reshape(-1, len(HEIGHTS)).max(axis=0).tolist()


def check_view(pid, model, xyz, exact, pred):
    delta = pred - exact
    err = np.linalg.norm(delta, axis=1)
    return dict(n_inside=int(camera.inside(pid, pred, model).sum()),
                max_sample_px=np.abs(delta[:, 0]).max(), max_line_px=np.abs(delta[:, 1]).max(),
                rms_px=np.sqrt(np.mean(err**2)), p95_px=np.percentile(err, 95), max_px=err.max(),
                worst_xyz_m=xyz[err.argmax()].tolist(), max_px_by_z=maxima_by_z(xyz, err))


def check_pair(pids, model, xyz, exact, pred, fit):
    """不排除误差大的点。任一投影出界时，choose 会拒绝对应候选。"""
    truth_uv = np.hstack([exact[p] for p in pids])
    ok = np.ones(len(xyz), dtype=bool)
    errors = []
    for p in pids:
        ok &= camera.inside(p, exact[p], model) & camera.inside(p, pred[p], model)
        errors.append(np.linalg.norm(pred[p] - exact[p], axis=1))
    delta = invert_pair(truth_uv, pids, model, fit) - xyz
    dz = delta[:, 2]
    return dict(n_inside=int(ok.sum()), max_px=np.max(errors),
                max_dxy_m=np.linalg.norm(delta[:, :2], axis=1).max(),
                bias_z_m=dz.mean(), rms_z_m=np.sqrt(np.mean(dz**2)),
                p95_abs_dz_m=np.percentile(np.abs(dz), 95), max_abs_dz_m=np.abs(dz).max(),
                worst_z_xyz_m=xyz[np.abs(dz).argmax()].tolist(),
                max_abs_dz_m_by_z=maxima_by_z(xyz, np.abs(dz)))


def run(cams, model):
    points = test_grid()
    radii = np.linalg.norm(points[:, :2], axis=1)
    views, exact_all = {}, {}
    for pid, spec in model["cameras"].items():
        print("Checking", pid, len(points), flush=True)
        uv = exact_all[pid] = reference(cams[pid], points, model)
        low, high = spec["bounds_px"]
        a = np.asarray(spec["A"])
        views[pid] = dict(scale_m_per_pixel=np.linalg.norm(np.linalg.inv(a[:, :2]), axis=0).tolist(),
                          uv_min_px=uv.min(axis=0).tolist(), uv_max_px=uv.max(axis=0).tolist(),
                          min_margin_px=np.minimum(uv-low, high-uv).min(axis=0).tolist(),
                          n_inside=int(camera.inside(pid, uv, model).sum()), checks={})
    pairs = {year: pair_geometry(pids, model, cams) for year, pids in model["pairs"].items()}
    for r in RADII:
        key = str(r)
        mask = radii <= r + 1e-9
        xyz = points[mask]
        exact = {pid: uv[mask] for pid, uv in exact_all.items()}
        for obj in [*views.values(), *pairs.values()]:
            obj["checks"][key] = dict(n=len(xyz))
        for method, fit in [("affine", None), ("quadratic", r)]:
            pred = {}
            for pid in views:
                pred[pid] = camera.project(pid, xyz, model, quadratic_radius_m=fit)
                views[pid]["checks"][key][method] = check_view(pid, model, xyz, exact[pid], pred[pid])
            for pair in pairs.values():
                pair["checks"][key][method] = check_pair(pair["pids"], model, xyz, exact, pred, fit)
    return dict(radii_m=RADII, max_abs_z_m=MAX_Z, heights_m=HEIGHTS.tolist(), n_per_view=len(points),
                validation_grid=dict(rings_m=RINGS, n_angles=AZIMUTHS, dz_m=1, includes_axis=True),
                fit_grid=dict(radii_fraction=TRAIN_FRACTIONS, n_angles=16, offset_turns=1/64,
                              heights_m=[-11.5, 0, 11.5], n_per_radius=len(fitting_grid(16))),
                views=views, pairs=pairs)
