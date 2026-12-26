"""Offline, region-independent adapter for two full-width, unsummed NAC left cameras."""
import ast
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from types import ModuleType

import numpy as np
from scipy.optimize import brentq

R = 1737400.
FRAME = "MOON_ME_DE421"
MODEL_HASH = "fae6d99e6a6b0a9e9ee0164fae3f5a961eb9d5eba661104160a09eed0ab00fbb"
FIXED = {"FRAME_ID": "LEFT", "PRODUCT_VERSION_ID": "v1.9", "PRODUCT_TYPE": "CDR",
         "LINE_SAMPLES": "5064", "LINES": "52224", "CROSSTRACK_SUMMING": "1",
         "SAMPLE_BITS": "16", "SAMPLE_TYPE": "LSB_INTEGER"}
VARIABLE = ("PRODUCT_ID", "LINE_EXPOSURE_DURATION", "LRO:SPACECRAFT_CLOCK_PREROLL_COUNT",
            "SPACECRAFT_CLOCK_START_COUNT", "SPACECRAFT_CLOCK_STOP_COUNT", "START_TIME", "STOP_TIME")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def header(record):
    """Only consume the documented in-memory metadata. No paths, headers or raster IO."""
    check(all(record.get(k) == v for k, v in FIXED.items()), "unsupported left camera mode")
    check(all(isinstance(record.get(k), str) and record[k].strip() for k in VARIABLE), "missing metadata")
    check(re.fullmatch(r"M[0-9]+LC", record["PRODUCT_ID"]), "not a left CDR identifier")
    parts = record["LINE_EXPOSURE_DURATION"].split()
    check(len(parts) == 2 and parts[1] == "<ms>" and 0 < float(parts[0]) < math.inf, "duration in ms")
    return {key: record[key] for key in (*FIXED, *VARIABLE)}


def model(backend, scenes):
    """Isolate the existing camera definitions from their unrelated default scene IO."""
    path = Path(__file__).resolve().parents[1]/"orbit/pushbroom.py"
    source = path.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(source).hexdigest() == MODEL_HASH, "unreviewed pushbroom implementation")
    tree = ast.parse(source, str(path))
    required = {"Ray", "NAC", "triangulate"}
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in required]
    check({node.name for node in tree.body} == required, "model interface")
    pb = ModuleType("_isolated_nac_left")
    pb.__dict__.update(dataclass=dataclass, np=np, sp=backend, math=math, brentq=brentq,
                       FRAME=FRAME, R0=R, SCENES=scenes)
    exec(compile(tree, str(path), "exec", dont_inherit=True), pb.__dict__)
    return pb


class Cameras(dict):
    """The caller owns the backend and its lifetime."""


def timing(c, backend, meta, intervals):
    edges = np.array([c.et(-.5), c.et(c.nl-.5)])
    centers = np.array([c.et(0.), c.et(c.nl-1.)])
    check(np.isfinite(edges).all() and edges[0] < edges[1], "invalid exposure interval")
    utc = np.array([backend.str2et(meta[tag+"_TIME"]) for tag in ("START", "STOP")])
    sclk = np.array([backend.scs2e(-85, meta["SPACECRAFT_CLOCK_"+tag+"_COUNT"])
                     for tag in ("START", "STOP")])
    check(np.all(abs(edges-utc)*1000 <= 1.), "UTC edge mismatch")
    check(np.all(abs(edges-sclk)*1000 <= .15), "SCLK edge mismatch")
    margins = {}
    for obj in (-85, -85000, -85600):
        spans = tuple(intervals.get(obj, ()))
        check(all(math.isfinite(a) and math.isfinite(b) and a < b for a, b in spans),
              "bad interval endpoints")
        hits = [(a, b) for a, b in spans if a <= edges[1] and b >= edges[0]]
        check(len(hits) == 1 and hits[0][0] <= edges[0] and hits[0][1] >= edges[1],
              f"missing or ambiguous complete interval {obj}")
        a, b = hits[0]
        margins[str(obj)] = [edges[0]-a, b-edges[1]]
    return dict(period_ms=1000*c.period, edge_et_s=edges.tolist(),
                edge_minus_utc_ms=((edges-utc)*1000).tolist(),
                edge_minus_sclk_ms=((edges-sclk)*1000).tolist(),
                center_minus_utc_ms=((centers-utc)*1000).tolist(),
                center_minus_sclk_ms=((centers-sclk)*1000).tolist(),
                declared_margins_s=margins)


@contextmanager
def pair(records, backend, intervals):
    """Consume two ordered mappings and per-object continuous ET intervals supplied in memory."""
    intervals = {obj: tuple(spans) for obj, spans in intervals.items()}
    records = [header(row) for row in records]
    scenes = {m["PRODUCT_ID"]: m for m in records}
    check(len(records) == len(scenes) == 2, "expected two distinct left cameras")
    pb = model(backend, scenes)
    cams = Cameras()
    cams.model, cams.clocks = pb, {}
    try:
        for pid, meta in scenes.items():
            c = pb.NAC(pid)
            check((c.id, c.frame, c.span, c.pitch, c.f, c.k, c.bore) ==
                  (-85600, "LRO_LROCNACL", (40, 5040), .007, 699.62, 1.81e-5, 2548.),
                  "unreviewed optics")
            cams.clocks[pid] = timing(c, backend, meta, intervals)
            for line in (-.5, (c.nl-1)/2, c.nl-.5):
                p, rotation = c.pose(line)
                check(np.shape(p) == (3,) and np.isfinite(p).all() and np.linalg.norm(p) > R
                      and np.shape(rotation) == (3, 3) and np.linalg.det(rotation) > 0
                      and np.max(abs(rotation.T@rotation-np.eye(3))) < 1.e-10, "invalid pose")
            cams[pid] = c
        yield cams
    finally:
        cams.clear()
        scenes.clear()


def world(lon_deg, lat_deg, h_m=0.):
    lon, lat, r = np.broadcast_arrays(np.deg2rad(lon_deg), np.deg2rad(lat_deg), R+np.asarray(h_m))
    check((np.isfinite(lon) & (abs(lat) <= np.pi/2) & np.isfinite(r) & (r > 0)).all(), "bad lon lat h")
    c = r*np.cos(lat)
    return np.stack((c*np.cos(lon), c*np.sin(lon), r*np.sin(lat)), axis=-1)


def esu(point):
    p = np.asarray(point, float)
    check(p.shape == (3,) and np.isfinite(p).all() and np.linalg.norm(p) > 0, "invalid vector")
    u = p/np.linalg.norm(p)
    e = np.array([-u[1], u[0], 0.])
    check(np.linalg.norm(e) > 1.e-12, "east undefined")
    e /= np.linalg.norm(e)
    return np.column_stack([e, np.cross(e, u), u])


def lonlat(east_m, north_m, origin):
    """Use the supplied origin as the standard parallel."""
    check(abs(origin[1]) < 90, 'invalid standard parallel')
    return (origin[0]+np.rad2deg(np.asarray(east_m)/(R*math.cos(math.radians(origin[1])))),
            origin[1]+np.rad2deg(np.asarray(north_m)/R))


def local(east_m, north_m, h_m=0., *, origin):
    return world(*lonlat(east_m, north_m, origin), h_m)


def jacobian(cam, point, step_m=4.):
    check(0 < step_m < math.inf, "derivative step")
    return np.column_stack([np.subtract(cam.project(point+v), cam.project(point-v))/(2*step_m)
                            for v in step_m*esu(point).T])


def project(cams, lon_deg, lat_deg, h_m=0.):
    check(len(cams) == 2, "closed or incomplete pair")
    p = world(lon_deg, lat_deg, h_m)
    check(p.shape == (3,), "scalar point required")
    results = {}
    for pid in cams:
        c = cams[pid]
        try:
            u, v = c.project(p)
        except ValueError as exc:
            if not str(exc).startswith(("f(a) and f(b)", "目标在相机背面", "超出近轴畸变可逆范围")):
                raise
            results[pid] = dict(sample=None, line=None, inside=False, reason=str(exc))
            continue
        check(math.isfinite(u) and math.isfinite(v), "invalid projected coordinates")
        ok = c.inside(u, v)
        reason = "ok" if ok else "outside_science_or_line_bounds"
        if ok and (c.pose(v)[0]-p) @ p <= 0:
            ok, reason = False, "not_near_side_of_test_sphere"
        results[pid] = dict(sample=u, line=v, inside=ok, reason=reason)
    return results


def envelope(cams, lon_deg, lat_deg, heights_m):
    h = np.asarray(list(heights_m), float)
    check(h.ndim == 1 and h.size and np.isfinite(h).all(), "invalid heights")
    return [dict(height_m=float(z), views=project(cams, lon_deg, lat_deg, z)) for z in h]


def build(geometry, cams, lon_E, lat_N, half=245):
    """Optional caller-supplied Grid/Lines classes, never load another project's data."""
    check(len(cams) == 2 and half > 0, "expected left pair and positive line radius")
    grid = geometry.Grid(lon_E, lat_N)
    point = world(lon_E, lat_N)
    check(grid.r == R and np.linalg.norm(point-grid.point) < 1.e-7 and
          np.linalg.norm(esu(point)-grid.axes) < 1.e-12, "grid convention")
    return tuple(geometry.Lines(grid, cams[pid], half=half) for pid in cams)
