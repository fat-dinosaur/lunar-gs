"""E008 RR point estimator. Per-call inputs are cameras, position, strips and bounds only."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"wide_transfer"
LOCK = "b3d6d4bd8cce43873b9ca686ac86fb16e151004fc2ad1dda2e7e8d2366900bf9"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(HERE/"plan.json") != LOCK:
    raise RuntimeError("changed E008 sparse plan")
PLAN = json.loads((HERE/"plan.json").read_bytes())
if digest(BASE/"wide_coarse.py") != PLAN["estimator_base_sha256"]:
    raise RuntimeError("unexpected sparse implementation")
sys.path.insert(0, str(BASE))
try:
    import wide_coarse as core
finally:
    sys.path.pop(0)
if core.HERE != BASE or core.R != PLAN["radius_m"]:
    raise ImportError("conflicting coarse implementation")

np, single_cpu = core.np, core.single_cpu
PIDS = tuple(PLAN["pids"])


@dataclass(frozen=True)
class Strip:
    """Same data, top, left fields as wide_stereo.Strip. Original CDR pixel coordinates."""
    data: np.ndarray
    top: int
    left: int = 0


def _bounds(value):
    if isinstance(value, (str, bytes)):
        raise ValueError("provide numeric intervals, not a CSV string")
    a = np.asarray(value)
    if a.size == 0 and a.shape in ((0,), (0, 2)):
        return []
    if a.shape == (2,):
        a = a[None, :]
    if (a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()):
        raise ValueError("bounds must be finite pairs")
    a = a.astype(float)
    if (abs(a).max() > 11000 or (a[:, 0] >= a[:, 1]).any()
            or (a[1:, 0] <= a[:-1, 1]).any()):
        raise ValueError("require ordered disjoint intervals inside geometry domain")
    return a.tolist()


def _permitted(height, intervals):
    for k, (lo, hi) in enumerate(intervals):
        if lo <= height <= hi:
            return ("ok" if lo+.1 < height < hi-.1 else "height_boundary"), k
    return "height_outside_bounds", None


def _pair(cams):
    pair = tuple(cams[k] for k in PIDS)
    for pid, c in zip(PIDS, pair):
        if (c.pid != pid or c.id != -85610 or tuple(c.span) != (24, 5024)
                or c.nl != 52224 or c.pitch >= 0):
            raise ValueError("require E008 right-head cameras in native orientation")
    return pair


def _arrays(strips):
    if len(strips) != 2:
        raise ValueError("require exactly two strips in PID order")
    images, masks, origins = [], [], []
    for strip in strips:
        data = np.asarray(strip.data)
        if data.ndim != 2 or data.dtype.kind != "f":
            raise ValueError("expected floating two-dimensional I/F")
        origin = np.asarray([strip.left, strip.top])
        if origin.dtype.kind not in "iu":
            raise ValueError("integer strip offsets required")
        x, y = map(int, origin)
        height, width = data.shape
        if min(x, y) < 0 or x+width > 5064 or y+height > 52224:
            raise ValueError("strip outside native array")
        col = x+np.arange(width)
        images.append(data)
        masks.append(np.isfinite(data) & (col >= 24) & (col < 5024))
        origins.append((x, y))
    return images, masks, origins


def _project(cameras, origins, masks, point, bias):
    sampled = []
    for i, (cam, (left, top), valid) in enumerate(zip(cameras, origins, masks)):
        try:
            u, v = cam.project(point)
        except ValueError:
            return None
        if not cam.inside(u, v) or (cam.pose(v)[0]-point)@point <= 0:
            return None
        x, y = u-left, v-top+i*bias
        if not (0 <= x < valid.shape[1]-1 and 0 <= y < valid.shape[0]-1):
            return None
        if not valid[int(y):int(y)+2, int(x):int(x)+2].all():
            return None
        sampled.append([float(x), float(y)])
    return sampled


def _decide(cameras, basis, origins, masks, intervals, solve_diag, best, result):
    h = best["plane_intercept_m"]
    code, selected = _permitted(h, intervals)
    if code != "ok":
        result["status"] = code
        return result
    delta = solve_diag["line_delta_px"]
    center = (core.R+h)*basis[:, 2]
    xy = _project(cameras, origins, masks, center, delta)
    if xy is None:
        result["status"] = "invalid_projected_center"
        return result
    result.update(status="ok", height_m=h, row_bias_px=delta, interval_index=selected,
                  strip_xy=xy, support=best)
    return result


def coarse(cams, lon, lat, strips, bounds):
    """One geocentric east/north query (degrees), no seed height or truth.

    Strips are an ordered pair of objects exposing data, top, left. bounds accepts
    a height pair or multiple disjoint pairs (m). The second measured line equals
    the nominal projected line plus row_bias_px. Numerical refusals return None.
    """
    info = {}
    out = dict(status="empty_bounds", height_m=None, row_bias_px=None, diagnostics=info)
    with single_cpu():
        intervals = _bounds(bounds)
        if not intervals:
            return out
        cameras = _pair(cams)
        basis = core._basis(float(lon), float(lat))
        images, masks, origins = _arrays(strips)
        if any(min(v.shape) < 32 or v.shape[1] <= 350 or v.sum() < 1024 for v in masks):
            out["status"] = "insufficient_valid_pixels"
            return out
        try:
            ties = core._match(cameras, basis, images, masks, info)
        except (ValueError, np.linalg.LinAlgError):
            out["status"] = "unprojectable_geometry"
            return out
        # Convert columns now. The reused solver adds the two line origins separately.
        ties[:, 0] += origins[0][0]
        ties[:, 2] += origins[1][0]
        solve = {}
        out["status"], sparse = core._solve(cameras, ties, [o[1] for o in origins], solve)
        for key in ("half_diff_px", "inliers", "line_nmad_px", "line_abs_p90_px",
                    "raw_gap_med_m", "gap_med_m", "angle_med_deg"):
            if key in solve:
                info[key] = solve[key]
        if sparse is None:
            return out
        out["status"], best = core._estimate(*sparse, basis, solve)
        for key in ("nearest_m", "selected_radius_m", "next_radius_difference_m"):
            if key in solve:
                info[key] = solve[key]
        info["fits"] = [{k: v for k, v in r.items() if k != "plane_intercept_m"}
                        for r in solve["fits"]]
        if best is None:
            return out
        return _decide(cameras, basis, origins, masks, intervals, solve, best, out)
