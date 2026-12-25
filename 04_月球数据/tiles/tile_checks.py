"""Geometry gates for the frozen ESU tile. No image, reference or fit input."""
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

PLAN = json.loads(Path(__file__).with_name("plan.json").read_text(encoding="utf-8"))
N, GRID, H = PLAN["n"], PLAN["gsd_m"], PLAN["limit_m"]
MID = (N-1)/2


class TileRejected(ValueError):
    """A failed observation. Keep its id, code and diagnostics in the denominator."""

    def __init__(self, code, **details):
        self.code, self.details = code, details
        super().__init__(f"{code} {details}")


def development_box(regions, lon, lat, radius, context):
    """Spherical cap bounding the whole support, including requested extra context."""
    if not (0 <= lon < 360 and -90 <= lat <= 90 and math.isfinite(radius)
            and radius > H and math.isfinite(context) and context >= 0):
        raise TileRejected("invalid_coordinates")
    arc = (PLAN["context_envelope_m"]+context)/(radius-H)
    dy = math.degrees(arc)
    if abs(lat)+dy >= 90:
        raise TileRejected("outside_development")
    dx = math.degrees(math.asin(min(1., math.sin(arc)/math.cos(math.radians(lat)))))
    # No longitude wrap can be wholly inside this Apollo 11 development area.
    west, east, south, north = lon-dx, lon+dx, lat-dy, lat+dy
    contained = False
    for r in regions:
        w, e = r["lon"]
        s, n = r["lat"]
        if r["role"] == "development":
            contained |= w < west <= east < e and s < south <= north < n
        elif west <= e and east >= w and south <= n and north >= s:
            raise TileRejected("excluded_region", region=r["name"])
    if not contained:
        raise TileRejected("outside_development")
    return [west, east, south, north]


def _plane(ray, origin, axes, z):
    """Exact native pixel ray -> ESU on the tangent plane at height z."""
    c, d = (ray.center-origin) @ axes, ray.direction @ axes
    if not (c[2] > H and d[2] < -1.e-6):
        raise TileRejected("invalid_ray")
    return c + ((z-c[2])/d[2])*d


def support(cam, pair, i, origin, axes):
    """Half-open native rectangle, with exactly Pair.ortho_patch's spline halo."""
    corners = np.array(list(product([0, N-1], repeat=2)))
    sl = pair.native(corners, i, N, GRID)
    lo = np.floor(sl.min(axis=0)).astype(int)-PLAN["halo_px"]
    hi = np.ceil(sl.max(axis=0)).astype(int)+PLAN["halo_px"]+1
    if np.any(lo < [cam.span[0], 0]) or np.any(hi > [cam.span[1], cam.nl]):
        raise TileRejected("support_outside_cdr", pid=cam.pid)
    # For fixed row/time and height the detector maps to a line segment on
    # the plane. Check both outer edges, every row centre and half-row edge.
    samples = (lo[0]-.5, np.nextafter(hi[0]-.5, -np.inf))
    edge = np.nextafter(hi[1]-.5, -np.inf)
    rmax = 0.
    for row in np.arange(lo[1]-.5, hi[1], .5):
        for col in samples:
            ray = cam.ray(col, min(row, edge))
            for z in (-H, H):
                xy = _plane(ray, origin, axes, z)[:2]
                r = float(np.linalg.norm(xy))
                if not r <= PLAN["context_envelope_m"]:
                    raise TileRejected("support_outside_envelope", pid=cam.pid)
                rmax = max(rmax, r)
    return [*lo.tolist(), *hi.tolist()], rmax


def probes(pair, required):
    """Ground box plus the two image prisms and independent equal-angle rings."""
    corners = np.array(list(product([-MID*GRID, MID*GRID], repeat=2)))
    vertices = []
    for z in (-H, H):
        vertices.extend(pair.ground(np.column_stack((corners, np.full(4, z)))))
        for i, a in enumerate(pair.A):
            # Fixed rectified pixel -> ESU as z changes, including row shear.
            xy = (corners/[pair.cosine[i], 1.]) @ pair.basis
            xy -= z*np.linalg.solve(a[:, :2], a[:, 2])
            vertices.extend(np.column_stack((xy, np.full(4, z))))
    extent = max(required, float(np.linalg.norm(np.array(vertices)[:, :2], axis=1).max()))
    radius = math.ceil(extent)
    if radius > PLAN["context_envelope_m"]:
        raise TileRejected("prism_outside_envelope")
    xy = [(0., 0.)]
    for fraction in PLAN["ring_fractions"]:
        for a in np.arange(PLAN["azimuths"])*(2*np.pi/PLAN["azimuths"]):
            xy.append((radius*fraction*np.cos(a), radius*fraction*np.sin(a)))
    xyz = [[x, y, z] for x, y in xy for z in PLAN["levels_m"]]
    return np.vstack((xyz, vertices)), extent, radius


def _project(cam, point):
    uv = cam.project(point)
    if not cam.inside(*uv):
        raise TileRejected("outside_cdr", pid=cam.pid)
    return uv


def _intersect(cams, uv, triangulate):
    return triangulate(*(c.ray(*p) for c, p in zip(cams, uv, strict=True)))


def _pixel_cycle(cam, pair, i, origin, axes):
    errors = []
    for cr in product([0., MID, N-1], repeat=2):
        uv = np.rint(pair.native(cr, i, N, GRID))
        ray = cam.ray(*uv)
        for z in (-H, 0., H):
            point = origin + axes @ _plane(ray, origin, axes, z)
            errors.append(np.linalg.norm(uv-_project(cam, point)))
    return float(np.max(errors))


def enforce(metrics):
    limits = {
        "affine_px": PLAN["max_px"], "inverse_dz_m": PLAN["max_dz_m"],
        "ray_dz_m": PLAN["max_dz_m"], "ray_gap_m": PLAN["max_ray_gap_m"],
        "closure_gap_m": PLAN["max_closure_m"], "closure_3d_m": PLAN["max_closure_m"],
        "reproject_px": PLAN["max_closure_px"], "pixel_cycle_px": PLAN["max_closure_px"],
    }
    failed = []
    for key, bound in limits.items():
        guard = PLAN["guard"] if key in ("affine_px", "inverse_dz_m", "ray_dz_m", "ray_gap_m") else 1.
        if not 0 <= guard*metrics[key] <= bound:
            failed.append(key)
    if failed:
        raise TileRejected("geometry_limit", failed=failed, maxima=metrics)


def check_pair(cams, pair, origin, axes, triangulate):
    diag = pair.check(N, GRID, H)
    esu, extent, radius = probes(pair, diag["radius_m"])
    points = origin + esu @ axes.T
    affine = np.stack([pair.b[i]+esu @ a.T for i, a in enumerate(pair.A)], axis=1)
    exact = np.array([[_project(c, p) for c in cams] for p in points])
    for i, cam in enumerate(cams):
        if not all(cam.inside(*uv) for uv in affine[:, i]):
            raise TileRejected("affine_outside_cdr", pid=cam.pid)
    rhs = (exact-pair.b).reshape(len(points), 4)
    inv, _, rank, _ = np.linalg.lstsq(pair.A.reshape(4, 3), rhs.T, rcond=None)
    if rank != 3:
        raise TileRejected("rank_deficient")

    # Path 1 closes exact pixels through the sensor. Path 2 sends the
    # *rectifier's* predicted pixels to the sensor, independent of the LS inverse.
    rows = []
    xyz = pair.local(esu)
    native = np.stack([pair.native(pair.uv(xyz, i, N, GRID), i, N, GRID)
                       for i in range(2)], axis=1)
    if not np.max(np.abs(native-affine)) < 1.e-8:
        raise TileRejected("rectification_mismatch")
    for p, uv, sl in zip(points, exact, native, strict=True):
        q, gap, angle = _intersect(cams, uv, triangulate)
        t, skew, _ = _intersect(cams, sl, triangulate)
        back = np.array([_project(cam, q) for cam in cams])
        rows.append([abs((t-p) @ axes[:, 2]), skew, gap, np.linalg.norm(q-p),
                     np.linalg.norm(back-uv, axis=1).max(), angle])
    stats = np.asarray(rows)
    if not np.isfinite(stats).all():
        raise TileRejected("nonfinite_intersection")
    pixel = [_pixel_cycle(c, pair, i, origin, axes) for i, c in enumerate(cams)]
    px = np.linalg.norm(affine-exact, axis=2).max(axis=0)
    metrics = dict(affine_px=float(px.max()),
                   inverse_dz_m=float(np.max(np.abs(inv[2]-esu[:, 2]))),
                   pixel_cycle_px=float(np.max(pixel)))
    keys = ("ray_dz_m", "ray_gap_m", "closure_gap_m", "closure_3d_m", "reproject_px")
    metrics.update(zip(keys, stats[:, :-1].max(axis=0).tolist(), strict=True))
    enforce(metrics)
    diag.update(radius_m=extent, validation_radius_m=radius,
                n_probes=len(esu), maxima=metrics, affine_px_by_view=px.tolist(),
                cycle_px_by_view=pixel, angle_deg=[float(stats[:, 5].min()), float(stats[:, 5].max())])
    return diag
