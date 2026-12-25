"""Frozen image-only vertical initialization. See API.md for batch semantics."""
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
import time

import numpy as np

from coarse_match import P, R, Reject, Projector, match
from coarse_io import (LINE_BIAS, build, bundle_sha256, cameras, contain, direction,
                       load_view, pb, plan_view, planning_points, policy, rectify)


def local_inputs(views, axes, h):
    """E002 inputs on the estimated tangent plane, without using outside pixels."""
    origin = (R+h)*axes[:, 2]
    cams = [v["cam"] for v in views]
    b = np.array([cam.project(origin) for cam in cams])
    a = np.stack([build.jacobian(cam, origin, axes, uv) for cam, uv in zip(cams, b)])
    pair = rectify.Pair.from_cameras(b, a)
    n, grid, limit = 64, .6, P["fine_half_range_m"]
    pair.check(n, grid, limit)
    corners = np.array(list(product([-18.9, 18.9], repeat=2)))
    checks = []
    for z in (-limit, 0., limit):
        checks.extend(pair.ground(np.column_stack((corners, np.full(4, z)))))
        for i in (0, 1):
            xy = (corners/[pair.cosine[i], 1.]) @ pair.basis
            xy -= z*np.linalg.solve(a[i, :, :2], a[i, :, 2])
            checks.extend(np.column_stack((xy, np.full(4, z))))
    esu = np.array(checks)
    exact = np.array([[cam.project(p) for cam in cams] for p in origin+esu @ axes.T])
    pred = np.stack([b[i]+esu @ a[i].T for i in range(2)], axis=1)
    px = float(np.linalg.norm(exact-pred, axis=2).max())
    inv, _, rank, _ = np.linalg.lstsq(a.reshape(4, 3), (exact-b).reshape(-1, 4).T, rcond=None)
    dz = float(np.max(np.abs(inv[2]-esu[:, 2])))
    if not (rank == 3 and px <= .08 and dz <= .08):
        raise Reject("local_affine", affine_px=px, inverse_m=dz)
    poses, images = [], []
    for i, view in enumerate(views):
        cam = cams[i]
        if not all(cam.inside(*uv) for uv in exact[:, i]):
            raise Reject("local_frame")
        center, rot = cam.pose(b[i, 1])
        bias = view["line_bias"]
        poses.append(dict(pid=cam.pid, center_m=center.tolist(), camera_to_me=rot.tolist(),
                          sensor_line=float(b[i, 1]), line_offset_px=bias,
                          line=float(b[i, 1]+bias), et_s=cam.et(b[i, 1])))
        left, top = view["rect"][:2]
        shifted = replace(pair, b=pair.b-[left, top-bias])
        patch = shifted.ortho_patch(view["iof"], 0, i, n, grid)
        images.append(rectify.radiometry(patch, [2, 98], [.1, .9])[0])
    # Return b in the raw CDR frame. Pose time and A were evaluated using
    # the sensor line. Cropped data and b shift together, leaving local uv unchanged.
    offsets = np.array([[0, v["line_bias"]] for v in views])
    pair = replace(pair, b=pair.b+offsets)
    model = dict(frame=pb.FRAME, radius_m=R+h, reference_radius_m=R,
                 origin_m=origin.tolist(), axes=axes.tolist(), poses=poses,
                 pids=[c.pid for c in cams], solution="grail")
    return dict(height_m=h, model=model, pair=pair, images=np.stack(images),
                affine_px=px, inverse_m=dz)


def estimate(views, cell, axes):
    projectors = [Projector(v, axes) for v in views]
    try:
        metrics = match(projectors)
        cell.update(metrics)
        if metrics["status"] == "ok":
            cell.update(local_inputs(views, axes, metrics["candidate_m"]))
    except Reject as exc:
        cell.update(status=exc.code, details=exc.details)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        cell.update(status="cell_geometry", details=str(exc))


class _Batch:
    def __init__(self, local, cams, role, config):
        self.folder = Path(local).resolve()/"imagery"
        self.cams = cams
        self.role = role
        self.bounds, self.guard, self.jobs = config
        self.index = 0

    def block(self, lon_deg, lat_deg, *, camera, side_m, context_m=0):
        t = time.perf_counter()
        if self.cams is None:
            raise RuntimeError("closed batch")
        lon, lat, side, context = map(float, (lon_deg, lat_deg, side_m, context_m))
        if not (camera in P["sides"] and 0 <= lon < 360 and -90 < lat < 90
                and 20 <= side <= 200 and math.isfinite(context) and context >= 0):
            raise ValueError("invalid block request")
        if self.role == "west_lalt" and camera != "LC":
            raise PermissionError("western role is LC only")
        if self.jobs is not None:
            spec = (camera, lon, lat, side, context)
            if self.index >= len(self.jobs) or self.jobs[self.index] != spec:
                raise PermissionError("request differs from frozen order")
            self.index += 1
        n = math.ceil(side/P["max_cell_m"])
        guard = self.guard+context
        result = dict(camera=camera, lon_deg=lon, lat_deg=lat, side_m=side,
                      role=self.role, guard_m=guard, n_axis=n, n_ok=0, cells=[], windows=[])
        views = []
        try:
            base = pb.geocentric(lat, lon, 1.)
            contain(self.bounds, base, guard, "centre_split")
            axes = build.basis(base)
            planning = planning_points(axes, side, self.bounds, guard)
            offsets = ((np.arange(n)+.5)/n-.5)*side
            for j, s in enumerate(offsets):
                for i, e in enumerate(offsets):
                    ray = direction(axes, e, s)
                    la, lo, _ = pb.geographic(ray)
                    result["cells"].append(dict(row=j, col=i, lon_deg=lo, lat_deg=la,
                                                status="not_read"))
            for prefix in P["scene_prefix"]:
                cam = self.cams[prefix+camera]
                view = plan_view(cam, planning, self.bounds, guard, LINE_BIAS[cam.pid])
                views.append(view)
                result["windows"].append(dict(pid=cam.pid, rect=view["rect"], box=view["box"]))
            # Never even open the first CDR until BOTH entire envelopes have passed.
            for view, info in zip(views, result["windows"]):
                load_view(self.folder, view)
                info["sha256"] = view["sha256"]
            for cell in result["cells"]:
                axis = pb.geocentric(cell["lat_deg"], cell["lon_deg"], 1.)
                estimate(views, cell, build.basis(axis))
            ok = sum(cell["status"] == "ok" for cell in result["cells"])
            result.update(n_ok=ok, status="ok" if ok == n*n else
                          ("partial" if ok else "no_confident_cells"))
        except Reject as exc:
            result.update(status=exc.code, details=exc.details)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result.update(status="block_geometry", details=str(exc))
        result["seconds"] = time.perf_counter()-t
        return result


@contextmanager
def open_coarse(local, *, policy_root, role="fit", seal=None, seal_sha256=None):
    """Default fit only. Separate ordered sealed forward batch for any later holdout."""
    cfg = policy(policy_root, role, seal, seal_sha256)
    with cameras(local) as cams:
        reader = _Batch(local, cams, role, cfg)
        try:
            yield reader
            if reader.jobs is not None and reader.index != len(reader.jobs):
                raise RuntimeError("incomplete sealed job")
        finally:
            reader.cams = None
