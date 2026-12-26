"""Batch NAC reader. Run from the repository root, with this folder on sys.path."""
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from tile_checks import (GRID, H, MID, N, PLAN, TileRejected, check_pair,
                         development_box, support)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORBIT, IMAGERY = HERE.parent/"orbit", HERE.parent/"imagery"
BASE, SRC = ROOT/"01_基础知识", ROOT/"05_算法代码/src"
PROTOCOLS = ROOT/"06_实验与结果/protocols"

# Bind the project's own readers without relying on an installed lunargs version.
_paths = list(map(str, (BASE, SRC, ORBIT, IMAGERY)))
sys.path[:0] = _paths
try:
    from affine_a11 import build
    from lunargs import rectify
    import pushbroom as pb
    import nac
    import fetch_nac
finally:
    del sys.path[:len(_paths)]
for _mod, _path in ((build, BASE/"affine_a11"), (rectify, SRC/"lunargs"),
                    (pb, ORBIT), (nac, IMAGERY), (fetch_nac, IMAGERY)):
    if Path(_mod.__file__).resolve().parent != _path:
        raise ImportError("conflicting module "+_mod.__name__)


def _protocol(name, digest):
    data = (PROTOCOLS/name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"{name} changed. Review tile policy before using this revision.")
    return json.loads(data)


def _contracts():
    policy = _protocol("A11_holdout.json", PLAN["holdout_sha256"])
    cfg = _protocol("E002.json", PLAN["e002_sha256"])
    if (PLAN["solution"] != "grail" or PLAN["frame"] != pb.FRAME
            or PLAN["anchor_me_m"] != pb.LRRR.tolist()
            or (cfg["n"], cfg["gsd_m"], cfg["stereo"]["max_abs_m"]) != (N, GRID, H)
            or cfg["radius_m"] != pb.R0
            or any(PLAN[k] != v for k, v in cfg["affine_limits"].items())):
        raise RuntimeError("orbit or E002 geometry mismatch")
    return policy["regions"], cfg["radiometry"]


def _scenes(pids):
    ids = tuple(pids)
    if len(ids) != 2 or any(p not in pb.SCENES for p in ids):
        raise ValueError("two registered NAC CDR product IDs required")
    if pb.SCENES[ids[0]]["ORBIT_NUMBER"] == pb.SCENES[ids[1]]["ORBIT_NUMBER"]:
        raise ValueError("same-orbit pair")
    return ids


def _label(folder, pid, entry):
    """Validate only the header of the IMG. nac.label reads the separate label."""
    path = folder/(pid+".IMG")
    label = folder/(pid+".lbl")
    scene = pb.SCENES[pid]
    size = int(scene["label_bytes"])
    with path.open("rb", buffering=0) as f:
        head = f.read(size)
    if (hashlib.sha256(head).hexdigest() != scene["label_sha256"]
            or label.stat().st_size != size or label.read_bytes() != head):
        raise RuntimeError("CDR label mismatch "+pid)
    meta = nac.label(label)
    offset, shape = nac.layout(meta)
    if (meta["PRODUCT_ID"] != pid or meta["PRODUCT_VERSION_ID"] != entry["cdr_version"]
            or shape != (int(scene["LINES"]), int(scene["LINE_SAMPLES"]))
            or offset != int(entry["offset_bytes"]) or entry["dtype"] != "<i2"
            or int(meta["VALID_MINIMUM"]) != int(entry["valid_min"])
            or float(meta["SCALING_FACTOR"]) != float(entry["scale_iof"])
            or path.stat().st_size != int(entry["bytes"])
            or path.stat().st_size != offset+2*math.prod(shape)):
        raise RuntimeError("CDR metadata mismatch "+pid)
    return path, meta, offset, shape[1]


def _read_dn(path, offset, stride, rect):
    """Read only a screened raw rectangle. No full rows, strip or scene digest."""
    left, top, right, bottom = rect
    count = 2*(right-left)
    data = bytearray()
    with path.open("rb", buffering=0) as f:
        for row in range(top, bottom):
            f.seek(offset + 2*(stride*row+left))
            chunk = f.read(count)
            if len(chunk) != count:
                raise OSError("short CDR window read")
            data.extend(chunk)
    return np.frombuffer(data, dtype="<i2").reshape(bottom-top, right-left)


def _image(source, support_info, pair, i, radio):
    path, meta, offset, stride = source
    rect, extent = support_info
    left, top, right, bottom = rect
    dn = _read_dn(path, offset, stride, rect)
    values = nac.to_iof(dn, meta)
    if not np.isfinite(values).all():
        raise TileRejected("invalid_dn", pid=path.stem, rect=rect)
    # Pair.ortho_patch accepts a line offset only. Preserve full sample
    # indices in RAM. The NaN padding never comes from the file.
    strip = np.full((bottom-top, stride), np.nan, dtype=np.float32)
    strip[:, left:right] = values
    patch = pair.ortho_patch(strip, top, i, N, GRID)
    im, stats = rectify.radiometry(patch, radio["percentiles"], radio["range"])
    if not np.isfinite(im).all():
        raise TileRejected("nonfinite_image", pid=path.stem)
    stats.update(window_sl=rect, support_m=extent, valid_dn=int(dn.size),
                 label_sha256=pb.SCENES[path.stem]["label_sha256"],
                 window_sha256=hashlib.sha256(dn).hexdigest())
    return im, stats


def _vectors(x):
    a = np.asarray(x, dtype=float)
    if a.shape[-1:] != (3,) or not np.isfinite(a).all():
        raise ValueError("expected finite (...,3) coordinates")
    return a


def grid_to_moon(pair, model, crh):
    """Rectified grid (column, row, tangent height m) -> ME XYZ in metres."""
    grid = _vectors(crh)
    xyz = (grid-[MID, MID, 0.])*[GRID, GRID, 1.]
    return np.asarray(model["origin_m"]) + pair.ground(xyz) @ np.asarray(model["axes"]).T


def moon_to_grid(pair, model, moon_m):
    """ME XYZ metres -> rectified grid (column, row, tangent height m)."""
    esu = (_vectors(moon_m)-model["origin_m"]) @ np.asarray(model["axes"])
    return pair.local(esu)/[GRID, GRID, 1.] + [MID, MID, 0.]


def native_from_esu(pair, model, diag, esu_m):
    """ESU (...,3) -> two full CDR (sample,line) predictions, no extrapolation."""
    esu = _vectors(esu_m)
    if (np.any(np.abs(esu[..., 2]) > H)
            or np.any(np.linalg.norm(esu[..., :2], axis=-1) > diag["validation_radius_m"])):
        raise TileRejected("outside_validated_prism")
    uv = np.stack([pair.b[i]+esu @ a.T for i, a in enumerate(pair.A)], axis=-2)
    for i, pid in enumerate(model["pids"]):
        lo, hi = model["bounds_px"][i]
        if not np.all((uv[..., i, :] >= lo) & (uv[..., i, :] < hi)):
            raise TileRejected("affine_outside_cdr", pid=pid)
    return uv


class _Reader:
    def __init__(self, cameras, sources, radius, context, policy, radio, provenance):
        self._cams = cameras
        self._sources = sources
        self._radius, self._context = radius, context
        self._policy, self._radio = policy, radio
        self.provenance = provenance

    def read(self, lon_deg, lat_deg):
        if self._cams is None:
            raise RuntimeError("open_tiles context is closed")
        lon, lat = float(lon_deg), float(lat_deg)
        box = development_box(self._policy, lon, lat, self._radius, self._context)
        cams = self._cams
        origin = pb.geocentric(lat, lon, self._radius)
        axes = build.basis(origin)
        try:
            b = np.array([cam.project(origin) for cam in cams])
            for cam, uv in zip(cams, b, strict=True):
                if not cam.inside(*uv):
                    raise TileRejected("centre_outside_cdr", pid=cam.pid)
            A = np.array([build.jacobian(c, origin, axes, uv)
                          for c, uv in zip(cams, b, strict=True)])
            pair = rectify.Pair.from_cameras(b, A)
            diag = check_pair(cams, pair, origin, axes, pb.triangulate)
            windows = [support(c, pair, i, origin, axes) for i, c in enumerate(cams)]
            # Both footprints must pass before reading the first DN.
            images, stats = zip(*[_image(self._sources[i], w, pair, i, self._radio)
                                  for i, w in enumerate(windows)])
        except TileRejected:
            raise
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            raise TileRejected("unusable_tile", reason=str(exc)) from exc
        ids = [c.pid for c in cams]
        model = dict(origin_m=origin.tolist(), axes=axes.tolist(), frame=pb.FRAME,
                     pids=ids, lon_deg=lon, lat_deg=lat, radius_m=self._radius,
                     reference_radius_m=pb.R0, solution=PLAN["solution"],
                     bounds_px=[[[c.span[0]-.5, -.5], [c.span[1]-.5, c.nl-.5]] for c in cams])
        diag.update(sources=dict(zip(ids, stats, strict=True)), role="development",
                    envelope_deg=box, context_m=self._context)
        return pair, np.stack(images), model, diag


@contextmanager
def open_tiles(local, *, pids, radius_m, context_m=0):
    """One GRAIL pool per fixed ordered pair, zero radius and extra context."""
    policy, radio = _contracts()
    ids = _scenes(pids)
    radius, context = float(radius_m), float(context_m)
    if not (math.isfinite(radius) and radius > H and math.isfinite(context) and context >= 0):
        raise ValueError("invalid radial datum or context")
    folder = Path(local).resolve()
    cache = folder/"orbit"
    provenance = build.inventory(pb, cache)
    with (IMAGERY/"manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = {r["product"]: r for r in csv.DictReader(f)}
    sources = [_label(folder/"imagery", p, manifest[p]) for p in ids]
    with pb.camera_set(cache=cache, solution=PLAN["solution"]) as all_cams:
        reader = _Reader([all_cams[p] for p in ids], sources, radius, context,
                         policy, radio, provenance)
        try:
            yield reader
        finally:
            reader._cams = None
