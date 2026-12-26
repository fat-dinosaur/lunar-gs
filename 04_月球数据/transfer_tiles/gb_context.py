"""Development-only source allowlist. Never load a full image, DTM or holdout window."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import sys

import numpy as np

from freeze_gb import HERE, PLAN, as_csv, centres
from gb_search import TileRejected

ROOT = HERE.parents[1]
ORBIT = HERE.parent/"transfer_orbit"
PRIMARY = tuple(PLAN["input"])
SECONDARY = tuple(PLAN["diagnosis_only"])
PIDS = PRIMARY+SECONDARY
N, GRID, H = PLAN["n"], PLAN["gsd_m"], PLAN["limit_m"]
MID = (N-1)/2
R = PLAN["reference_radius_m"]
HASHES = (
    "7d7005b8f9c7faca6d6fcf73254f80d94a5da93d3135b2e8665531ad6c177d72",
    "cacaa7c5c2f1d42814c9851803b33f7f4f6094e9216e16e75f24d77473fa838c",
    "1bdfa075884703debee689905f8bb6e7c901eb17eb87a4de447ea1ae33cfd52b",
    "c568ff0bc3ba34c3f8bf01011e8b730a21309a12294249bfae2e8fc0b54b442c",
)


def guard_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("changed input "+path.name)


def policy():
    guard_file(HERE/"plan.json", "94c5e067a21a6e99bd88a00a105fd38535c8fde56807e9cbb9f31453a502448c")
    guard_file(HERE/"centres.csv", "889f7a38aacb32bb34fffe951256a969afe3adde16ace2666562721ac895b0a3")
    guard_file(ORBIT/"protocol.json", PLAN["protocol_sha256"])
    if (HERE/"centres.csv").read_bytes() != as_csv():
        raise RuntimeError("grid mismatch")


def site_for(lon, lat):
    matches = [r for r in centres() if abs(float(lon)-r["lon_deg"]) < 1e-10
               and abs(float(lat)-r["lat_deg"]) < 1e-10]
    if len(matches) != 1:
        raise TileRejected("outside_frozen_centres")
    return matches[0]


def allowed(pid, first, stop):
    idx = PIDS.index(pid)
    lo, hi = PLAN["allowed_rows"][idx]
    a, b = PLAN["blocked_rows"][idx]
    if not (lo <= first < stop <= hi and (stop <= a or first >= b)):
        raise TileRejected("outside_development_strip", pid=pid)


def raw_strip(folder, pid):
    idx = PIDS.index(pid)
    first, stop = PLAN["allowed_rows"][idx]
    allowed(pid, first, stop)
    path = folder/f"{pid}.{first}.2560.raw"
    if path.is_symlink() or path.stat().st_size != 2560*5064*2 or stop-first != 2560:
        raise RuntimeError("require original development strip "+pid)
    guard_file(path, HASHES[idx])
    return first, np.memmap(path, mode="r", dtype="<i2", shape=(2560, 5064))


def dependencies(shared):
    src = shared/"05_算法代码/src"
    checks = shared/"04_月球数据/tiles/tile_checks.py"
    guard_file(src/"lunargs/rectify.py", PLAN["rectify_sha256"])
    guard_file(checks, PLAN["tile_checks_sha256"])
    sys.path[:0] = [str(ORBIT), str(src)]
    try:
        import runtime as rt
        import geometry
        import local_model
        from lunargs import rectify
    finally:
        del sys.path[:2]
    for module, parent in [(rt, ORBIT), (geometry, ORBIT), (local_model, ORBIT), (rectify, src/"lunargs")]:
        if Path(module.__file__).resolve().parent != parent:
            raise ImportError("conflicting module "+module.__name__)
    gates = rt.module("_gb_tile_checks", checks)
    for k in ("n", "gsd_m", "limit_m", "context_envelope_m", "halo_px", "ring_fractions",
              "azimuths", "levels_m", "guard", "max_px", "max_dz_m", "max_ray_gap_m",
              "max_closure_m", "max_closure_px"):
        if gates.PLAN[k] != PLAN[k]:
            raise RuntimeError("geometry policy changed: "+k)
    return rt, geometry.basis, local_model.derivative, rectify, gates


@contextmanager
def session(local, shared=None):
    policy()
    local = Path(local).resolve()
    shared = Path(shared).resolve() if shared else local.parent
    rt, basis, derivative, rectify, gates = dependencies(shared)
    pb, files, _ = rt.setup(shared)
    folder = local/"transfer"
    if list(pb.SCENES) != list(PIDS) or pb.R0 != R:
        raise RuntimeError("wrong scene registration")
    pb.verify_labels(folder)
    with rt.cameras(pb, files, PLAN["solution"]) as cams:
        yield pb, cams, folder, basis, derivative, rectify, gates
