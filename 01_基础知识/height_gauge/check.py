"""独立复核 HG01 代数、反例、原始记录和可选的逐行复算。"""
import argparse
import json
from pathlib import Path

import numpy as np

import gauge
from geometry import B, D, G, HERE, PIDS, ROOT, disk, digest, fit


def stable_compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            if key not in ("numpy", "versions"):
                stable_compare(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            stable_compare(x, y)
    elif isinstance(a, str):
        assert a == b
    else:
        np.testing.assert_allclose(a, b, atol=1.e-9, rtol=1.e-7)


def operator(x, z, baselines, scales):
    """不用相消公式，直接把每个点的自由高度和每个图像的未知改正放入同一组方程。"""
    n = len(z)
    matrices = []
    for i, (d, b) in enumerate(zip(baselines, scales, strict=True)):
        u = (x + z[:, None] * d) @ b.T
        jac = np.kron(np.eye(n), (b @ d)[:, None])
        align = np.kron(np.column_stack([u, np.ones(n)]), np.eye(2))
        mapping = np.zeros((2 * n, n + 6 * len(baselines)))
        mapping[:, :n] = jac
        mapping[:, n + i*6:n + (i+1)*6] = align
        matrices.append(mapping)
    return np.vstack(matrices)


def check_minimum(doc):
    # 消去中心点的高度，强制深度改变 0.02 m，再同时求其他 64 点和各图仿射。
    for k, item in enumerate(doc["depth_certificate"]):
        count = k % 3 + 2
        x, z = disk(depth=item["depth_m"])
        matrix = operator(x, z, D[1:count], B[1:count])
        target = matrix[:, 0] * item["requested_change_m"]
        matrix[:, len(z)-16:len(z)] += matrix[:, :1] / 16
        free = matrix[:, 1:]
        params = np.linalg.lstsq(free, target, rcond=None)[0]
        norm = np.linalg.norm(free @ params - target)
        np.testing.assert_allclose(norm, item["min_norm_px"], atol=1.e-9, rtol=0)
        if not item["depth_m"]:
            np.testing.assert_allclose(norm, item["constrained_lower_norm_px"], atol=1.e-9)


def check_boundaries():
    x, z = disk()
    n = len(x)
    for m, expected in [(1, 3), (2, 2), (3, 1)]:
        system = operator(x, z, D[1:m+1], B[1:m+1])
        assert system.shape[1] - np.linalg.matrix_rank(system) == expected
    # 两条不同长度却共线的基线保留横向倾斜自由度，强制 gamma=0。
    d = np.array([[1., 0.], [2., 0.]])
    sys = operator(x, z, d, np.repeat(np.eye(2)[None], 2, axis=0))
    assert sys.shape[1] - np.linalg.matrix_rank(sys) == 2
    tail = sys[:, n:]
    def unabsorbed(heights):
        u = sys[:, :n] @ heights
        return np.linalg.norm(u - tail @ np.linalg.lstsq(tail, u, rcond=None)[0])
    assert unabsorbed(x[:, 1]) < 1.e-9
    assert unabsorbed(.1 * z + .1 * x[:, 0]) > .01
    # 四景共同观察平面，但输入地形无三维跨度，仍能隐藏任意平面倾斜。
    flat = operator(x, z * 0, D[1:], B[1:])
    assert flat.shape[1] - np.linalg.matrix_rank(flat) == 3
    # 基线趋零时，非仿射扰动在平面上残差随基线长度成比例。
    for j in [0., 1.e-6, 1.]:
        u = x + z[:, None] * np.array([j, 0.])
        res, _ = fit(x, u - x)
        np.testing.assert_allclose(np.linalg.norm(res), j * np.linalg.norm(z - z.mean()),
                                   atol=1.e-9, rtol=0)
    # 两个互不共享副景的子图，即使共用已标定参考，也允许各自不同的整体抬高。
    h = np.where(np.arange(n) < 32, 1., -1.)
    assert np.linalg.norm(h - h.mean()) > 1.
    for i, sl in enumerate([slice(None, 32), slice(32, None)], 1):
        res, _ = fit(x[sl], h[sl, None] * G[i], affine=False)
        np.testing.assert_allclose(res, 0., atol=1.e-9)
    # 三景共用同一零点时仅列改正无法严格消除行偏差。双景自由参考允许精确相消。
    assert gauge.columns(2)["rms_line_px"] < 1.e-9
    assert gauge.columns(3)["rms_line_px"] > .001
    assert abs(G[1, 1]) > .003
    # 当所有图像的尺度均自由，整体缩放仍是精确解。
    np.testing.assert_allclose(gauge.images(1.01*x, 1.01*z) / 1.01, gauge.images(x, z),
                               atol=1.e-9, rtol=0)


def check_camera_family():
    # 文献检索后的补充检查。自由 2x4 相机矩阵可同步吸收任意深度缩放。
    x, z = disk()
    xyz = np.c_[x, z]
    h = np.diag([1., 1., 1.01])
    for i in range(1, len(PIDS)):
        p = np.column_stack((B[i], G[i]))
        moved = p @ np.linalg.inv(h)
        np.testing.assert_allclose(xyz @ h.T @ moved.T, xyz @ p.T, atol=1.e-9)
        ray = np.r_[-D[i], 1.]
        np.testing.assert_allclose(p @ ray, 0., atol=1.e-9)
        assert np.linalg.norm(moved @ ray) > .001
        # 固定沿高度视差方向的一个标量增益，允许其他仿射项，验证深度闭合式。
        g = G[i]
        e = g / np.linalg.norm(g)
        t = np.array([-e[1], e[0]])
        m = np.eye(2) + .02 * np.outer(t, e) - .03 * np.outer(e, t)
        obs = xyz @ p.T @ m.T + np.array([11., -27.])
        est = (obs[-16:].mean(axis=0) - obs[0]) @ g / (g @ g)
        np.testing.assert_allclose(est, 2., atol=1.e-9, rtol=0)


def check_contrast_ratio():
    x, z = disk()
    # 环1、环4相对中心。已知外圈深度时可恢复内圈深度，不需要知道影像仿射。
    contrast = np.zeros((2, len(z)))
    contrast[:, 0] = -1
    contrast[0, 1:17] = 1 / 16
    contrast[1, -16:] = 1 / 16
    blocks = []
    for i, u in enumerate(gauge.images(x, z)):
        m = np.array([[1 + .05 * i, -.1 * i], [.1, 1 + .03 * i]])
        obs = u @ m.T + 11 * i
        blocks.append(contrast @ obs)
    np.testing.assert_allclose(blocks[0], 0., atol=1.e-9)
    response = np.hstack(blocks[1:])
    np.testing.assert_allclose(response[0], response[1] / 16, atol=1.e-9)
    response[0, 0] += .1 / 16  # 单点列错配 0.1 px
    assert np.linalg.matrix_rank(response, tol=1.e-9) == 2


def check_anchor():
    # 在副景换算成米的像平面中检查锚的方向。两点间距 24 m。
    d = D[1]
    normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    for axis, fixes_depth in [(d / np.linalg.norm(d), True), (normal, False)]:
        y = np.stack([-12 * axis, 12 * axis])
        anchors = np.c_[np.ones(2), y]
        goal = np.r_[0., d]
        residual = goal - np.linalg.lstsq(anchors.T, goal, rcond=None)[0] @ anchors
        assert (np.linalg.norm(residual) < 1.e-9) == fixes_depth
        if fixes_depth:
            assert np.linalg.matrix_rank(anchors) == 2
            # 加第三个不共线的锚才消除所有偏差。
            assert np.linalg.matrix_rank(np.vstack([anchors, np.r_[1., normal]])) == 3


def check_data(cache=None):
    affine, push = (json.loads((HERE / name).read_text(encoding="utf8"))
                    for name in ("affine.json", "push.json"))
    for doc in (affine, push):
        for key, sha in doc["inputs"].items():
            assert digest(ROOT / key) == sha
    stable_compare(affine, gauge.run())
    check_minimum(affine)
    check_boundaries()
    check_anchor()
    check_camera_family()
    check_contrast_ratio()
    for group in ["splat", "splat_distinct_depths"]:
        for row in affine[group].values():
            assert max(row[k] for k in ("center_max_px", "footprint_max_px2",
                                        "fixed_order_max")) < 1.e-9
        assert affine[group][PIDS[1]]["fixed_covariance_max"] > 1.e-6
    assert affine["splat"][PIDS[1]]["resorted_max"] > .01
    assert all(v["changed_order_slots"] == 0 and v["resorted_max"] < 1.e-9
               for v in affine["splat_distinct_depths"].values())
    assert all(v["residual"]["max_norm_px"] < 1.e-9
               for v in affine["quadratic_flat_to_10cm"].values())
    assert len(push["records"]) == 8
    for item in push["records"]:
        assert item["requested_z_error_m"] < 1.e-8
        assert list(item["cameras"]) == PIDS[1:]
        for row in item["cameras"].values():
            models = row["models"]
            assert models["affine"]["translation"]["max_norm_px"] < 1.e-9
            for label in ("quadratic", "project", "refined"):
                test = models[label]
                assert test["translation"]["rms_norm_px"] > 1.e-4
                assert test["affine"]["rms_norm_px"] <= test["translation"]["rms_norm_px"]
            assert row["max_refine_step_change_px"][0] < 1.e-6
    if cache:
        import push_check
        stable_compare(push, push_check.run(cache))
    print("HG01 OK: rank, direct constrained solve, anchor, splat, hashes, push records",
          "+ SPICE recomputation" if cache else "(offline)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="指定 GRAIL 缓存时另做完整逐行复算")
    args = parser.parse_args()
    check_data(args.cache)
