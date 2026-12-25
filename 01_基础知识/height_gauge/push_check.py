"""固定参考景原生像元，检验沿射线抬高 1 m 的有限推扫效应。"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import scipy

from geometry import (B, B0, G, K, MODEL, ORBIT, PIDS, camera, digest, disk, emit,
                      fit, measurement, metadata)

sys.path.insert(0, str(ORBIT))
import pushbroom as pb  # noqa: E402

AXES = np.array(MODEL["axes"])
ORIGIN = np.array(MODEL["origin_m"])
LABELS = ["affine", "quadratic", "project", "refined"]


def verify(cache):
    if not np.allclose(ORIGIN, pb.LRRR, rtol=0, atol=1e-9):
        raise ValueError("origin mismatch")
    hashes = {}
    with (ORBIT / "kernels.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["solution"] in ("both", "grail"):
                file = cache / row["filename"]
                if file.stat().st_size != int(row["bytes"]) or digest(file) != row["sha256"]:
                    raise ValueError(f"invalid kernel {file}")
                hashes[row["filename"]] = row["sha256"]
    return hashes


def refine(c, world, line, step):
    # 以行根邻域的两个实际 ET 采样，插值相机坐标 x=0 的位置和时刻。
    # 避免在约 4e8 秒的 ET 上直接累加亚微秒位移再作差。
    def focal(l):
        center, rot = c.pose(l)
        return rot.T @ (world - center)

    left, right = line - step, line + step
    a, b = focal(left), focal(right)
    if a[0] * b[0] > 0:
        raise ValueError("not bracketed")
    frac = a[0] / (a[0] - b[0])
    _, y, z = a + frac * (b - a)
    t0 = c.et(left)
    l = ((t0 - c.et0) + frac * (c.et(right) - t0)) / c.period
    yu = c.f * y / z
    yd = 2 * yu / (1 + np.sqrt(1 - 4 * c.k * yu**2))
    return np.array([yd / c.pitch + c.bore - 1, l])


def project(c, points):
    out = []
    for world in points:
        raw = c.project(world)
        if not c.inside(*raw):
            raise ValueError("outside science image")
        out.append([raw, refine(c, world, raw[1], .03), refine(c, world, raw[1], .10)])
    return np.asarray(out)


def on_ray(c, uv, heights):
    centers, dirs = [], []
    for u in uv:
        ray = c.ray(*u)
        centers.append(ray.center)
        dirs.append(ray.direction)
    centers, dirs = np.array(centers), np.array(dirs)
    base = (centers - ORIGIN) @ AXES[:, 2]
    depth = (heights - base) / (dirs @ AXES[:, 2])
    if (depth <= 0).any():
        raise ValueError("behind camera")
    return centers + depth[:, None] * dirs


def local_points(uv, x, heights, radius=None):
    # 二次参考投影反解。距一次模型很近，使用一次模型为预条件的固定点迭代。
    xyz = np.c_[x - heights[:, None] * K[0], heights]
    if radius:
        for _ in range(6):
            gap = uv - camera.project(PIDS[0], xyz, quadratic_radius_m=radius)
            xyz[:, :2] += gap @ np.linalg.inv(B[0]).T
    err = camera.project(PIDS[0], xyz, quadratic_radius_m=radius) - uv
    if np.abs(err).max() > 1e-9:
        raise ValueError("reference ray iteration failed")
    return xyz


def run_scene(cams, radius, depth):
    x, z = disk(radius, depth)
    x = np.vstack((x, x))
    uv = x @ B[0].T + B0[0]
    heights = np.r_[z, z + 1.]
    world = on_ray(cams[PIDS[0]], uv, heights)
    ray_error = np.max(np.abs((world - ORIGIN) @ AXES[:, 2] - heights))
    if ray_error > 1.e-8:
        raise ValueError("wrong reference height")
    first = local_points(uv, x, heights)
    second = local_points(uv, x, heights, radius)
    n = len(z)
    out = {}
    for i, pid in enumerate(PIDS[1:], 1):
        nxt = project(cams[pid], world)
        refdelta = nxt[n:] - nxt[:n]
        variation = np.abs(refdelta[:, 1] - refdelta[:, 2]).max(axis=0)
        rawdiff = np.abs(refdelta[:, 1] - refdelta[:, 0]).max(axis=0)
        models = [camera.project(pid, first),
                  camera.project(pid, second, quadratic_radius_m=radius),
                  nxt[:, 0], nxt[:, 1]]
        stats = {}
        for label, y in zip(LABELS, models, strict=True):
            a, b = y[:n], y[n:]
            delta = b - a
            shift, shift_m = fit(a, delta, False)
            warp, affine_m = fit(a, delta, True)
            if label == "affine":
                np.testing.assert_allclose(delta, np.broadcast_to(G[i], delta.shape), atol=1e-9, rtol=0)
            stats[label] = dict(shift_col_line_px=shift_m[0], translation=measurement(shift),
                                affine=measurement(warp),
                                warp_gradient_norm=np.linalg.norm(affine_m[1:], 2),
                                half_range_col_line_px=np.ptp(delta, axis=0) / 2)
        out[pid] = dict(models=stats, max_refine_step_change_px=variation,
                        max_refined_vs_raw_px=rawdiff)
    return dict(radius_m=radius, depth_m=depth, requested_z_error_m=ray_error, cameras=out)


def run(cache):
    hashes = verify(cache)
    with pb.camera_set(cache, solution="grail") as cams:
        records = [run_scene(cams, radius, depth)
                   for radius in [16, 32, 64, 128] for depth in [0., 2.]]
    return dict(inputs=metadata(Path(__file__), ORBIT / "pushbroom.py", ORBIT / "scenes.csv",
                                ORBIT / "kernels.csv"),
                kernels=hashes, versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                                             spiceypy=pb.sp.__version__),
                reference=PIDS[0], dz_m=1., n=65, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=pb.CACHE)
    parser.add_argument("--save", action="store_true", help="改写本目录 push.json")
    args = parser.parse_args()
    emit(run(args.cache), "push.json" if args.save else None)
