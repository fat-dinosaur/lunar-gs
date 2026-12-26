"""Raw E008 right NAC geometry. No image, raster or altimeter input path."""
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from lunokhod_orbit.acquire import CACHE, PIDS, check, digest
from lalt_orbit.runtime import R as REF_RADIUS, FRAME as REF_FRAME, esu, jacobian, world

PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf8"))
R = PLAN["radius_m"]
CENTER = tuple(PLAN["catalogue"])
PROBE = tuple(PLAN["probe"])
FRAME = PLAN["reference_frame"]
check(R == REF_RADIUS and FRAME == REF_FRAME and list(PIDS) == PLAN["products"], "geometry contract")


def lonlat(east_m, north_m, origin=CENTER):
    return (origin[0] + np.rad2deg(np.asarray(east_m)/(R*np.cos(np.deg2rad(CENTER[1])))),
            origin[1] + np.rad2deg(np.asarray(north_m)/R))


def local(east_m, north_m, h_m=0., origin=CENTER):
    """Same standard parallel as the frozen ODE screen. For south offsets negate north."""
    return world(*lonlat(east_m, north_m, origin), h_m)


def parsed(pid, timing="pds3"):
    check(pid in PIDS and timing in ("pds3", "xml"), "unknown scene or clock")
    label = (CACHE / (pid+".lbl")).read_bytes()
    check(len(label) == 5064 and label.rstrip().endswith(b"END"), "attached label boundary")
    meta = {k: v.strip().strip('"') for k, v in re.findall(
        r"^[ \t]*([A-Z0-9_:^]+)[ \t]*=[ \t]*(.+)$", label.decode("ascii"), flags=re.MULTILINE)}
    xml = ET.parse(CACHE / (pid+".xml")).getroot()

    def read(key):
        return xml.findtext(".//{*}"+key)

    required = {"PRODUCT_ID": pid, "FRAME_ID": "RIGHT", "PRODUCT_TYPE": "CDR",
                "PRODUCT_VERSION_ID": "v1.9", "CROSSTRACK_SUMMING": "1", "RECORD_BYTES": "5064",
                "LABEL_RECORDS": "1", "^IMAGE": "2", "SAMPLE_BITS": "16", "SAMPLE_TYPE": "LSB_INTEGER",
                "LINES": "52224", "LINE_SAMPLES": "5064", "DATA_QUALITY_ID": "0",
                "ORBIT_NUMBER": str(PLAN["orbits"][PIDS.index(pid)])}
    check(all(meta[k] == v for k, v in required.items()), "different PDS3 scene")
    for field in ("FRAME_ID", "ORBIT_NUMBER", "PRODUCT_VERSION_ID", "CROSSTRACK_SUMMING",
                  "LRO:SPACECRAFT_CLOCK_PREROLL_COUNT", "SPACECRAFT_CLOCK_START_COUNT",
                  "SPACECRAFT_CLOCK_STOP_COUNT", "LRO:LINE_EXPOSURE_CODE", "LRO:LINE_CODE"):
        check(read(field.split(":")[-1].lower()) == meta[field], pid+" "+field)
    for tag, key in (("START_TIME", "start_date_time"), ("STOP_TIME", "stop_date_time"),
                     ("LRO:PREROLL_TIME", "preroll_time")):
        check(datetime.fromisoformat(meta[tag]) == datetime.fromisoformat(read(key).removesuffix("Z")), tag)
    check(read("file_name") == pid+".IMG" and int(read("file_size")) == 5064*(1+2*52224)
          and xml.findtext(".//{*}Array_2D_Image/{*}offset") == "5064"
          and xml.findtext(".//{*}Header/{*}object_length") == "5064"
          and read("data_type") == "SignedLSB2" and read("horizontal_display_direction") == "Left to Right"
          and read("vertical_display_direction") == "Top to Bottom", "PDS4 geometry differs")
    axes = {a.findtext("{*}axis_name"): a.findtext("{*}elements") for a in xml.findall(".//{*}Axis_Array")}
    check(axes == {"Sample": "5064", "Line": "52224"}, "array shape")
    line = read("line_exposure_duration")
    check(xml.find(".//{*}line_exposure_duration").attrib["unit"] == "ms"
          and meta["LINE_EXPOSURE_DURATION"] == f"{float(line):.6f} <ms>", "line duration differs")
    if timing == "xml":
        meta["LINE_EXPOSURE_DURATION"] = line+" <ms>"
    meta.update(label_sha256=digest(CACHE / (pid+".lbl")), label_bytes=len(label))
    return meta


def internals(shared, solution, timing, bus):
    check(bus in ("v02", "v01"), "unknown platform CK")
    shared = Path(shared).resolve() if shared else ROOT
    check(solution in ("grail", "regular"), "unknown SPK")
    pb_path = HERE.parent / "orbit/pushbroom.py"
    h = hashlib.sha256(pb_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    check(h == "fae6d99e6a6b0a9e9ee0164fae3f5a961eb9d5eba661104160a09eed0ab00fbb", "model changed")
    package = shared / "local/pkg/Lib/site-packages"
    if (package / "spiceypy").is_dir() and str(package) not in sys.path:
        sys.path.append(str(package))
    spec = importlib.util.spec_from_file_location("_lunokhod_pb", pb_path)
    pb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pb
    spec.loader.exec_module(pb)
    check(pb.sp.ktotal("ALL") == 0, "open a process with an empty SPICE pool")
    with (HERE / "inputs.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    files = []
    for row in rows:
        if row["solution"] not in ("both", solution, bus):
            continue
        name = row["file"]
        check(Path(name).name == name and row["pool"] in ("orbit", "lalt_orbit", "local"), name)
        parent = CACHE if row["pool"] == "local" else shared / "local" / row["pool"]
        path = parent / name
        check(path.stat().st_size == int(row["bytes"]) and digest(path) == row["sha256"], name)
        if row["kind"] != "label":
            files.append(path)
    check(len(files) == 13 and len(set(files)) == len(files), "unexpected kernel inventory")
    pb.SCENES = {pid: parsed(pid, timing) for pid in PIDS}
    check(pb.R0 == R and pb.FRAME == FRAME, "reference mismatch")
    return pb, files


def coverage(sp, cams):
    out = {pid: {} for pid in cams}
    for kind in ("SPK", "CK"):
        for j in range(sp.ktotal(kind)):
            path = sp.kdata(j, kind)[0]
            objects = sp.spkobj(path) if kind == "SPK" else sp.ckobj(path)
            for obj in objects:
                if obj not in (-85, -85000, -85610):
                    continue
                win = (sp.spkcov(path, obj) if kind == "SPK" else
                       sp.ckcov(path, obj, False, "INTERVAL", 0., "TDB"))
                for pid, cam in cams.items():
                    lo, hi = cam.et(-.5), cam.et(cam.nl-.5)
                    check(sp.wnincd(lo, hi, win), f"{pid} has a {kind} gap in {Path(path).name}")
                    check(str(obj) not in out[pid], "ambiguous kernel coverage")
                    u, v = next((a, b) for a, b in zip(list(win)[::2], list(win)[1::2]) if a <= lo <= hi <= b)
                    out[pid][str(obj)] = dict(file=Path(path).name, margin_s=min(lo-u, v-hi))
    check(all(set(e) == {"-85", "-85000", "-85610"} for e in out.values()), "incomplete kernel coverage")
    return out


class Cameras(dict):
    """Camera instances require an open pair context. Never retain them after exit."""


@contextmanager
def pair(shared=None, solution="grail", timing="pds3", bus="v02"):
    pb, files = internals(shared, solution, timing, bus)
    try:
        for path in files:
            filename = os.path.relpath(path)
            check(filename.isascii(), "run at worktree root for relative ASCII paths")
            pb.sp.furnsh(filename)
        check(pb.sp.ktotal("ALL") == 13, "unexpected kernel pool")
        cams = Cameras((pid, pb.NAC(pid)) for pid in PIDS)
        check(all(c.pitch == -.007 and c.bore == 2496. and c.k == 1.83e-5 and c.f == 701.57
                  and c.id == -85610 and c.span == (24, 5024) for c in cams.values()), "right head")
        cams.model = pb
        cams.coverage = coverage(pb.sp, cams)
        yield cams
    finally:
        pb.sp.kclear()


def project(cams, lon_deg, lat_deg, h_m=0.):
    """Return full CDR indices. Never silently crop outside-science predictions."""
    point = world(lon_deg, lat_deg, h_m)
    check(point.shape == (3,), "one point per call")
    out = {}
    for pid in PIDS:
        c = cams[pid]
        try:
            s, l = c.project(point)
        except ValueError as exc:
            out[pid] = dict(inside=False, sample=None, line=None, reason=str(exc))
            continue
        ok = c.inside(s, l)
        reason = "ok" if ok else "outside_science_or_line_bounds"
        if ok and point @ (c.pose(l)[0]-point) <= 0:
            ok, reason = False, "not_near_side_of_test_sphere"
        out[pid] = dict(inside=ok, sample=s, line=l, reason=reason)
    return out


def envelope(cams, lon_deg, lat_deg, heights_m):
    """Explicit samples only. No assumption of monotonicity or continuous visibility."""
    h = np.asarray(list(heights_m), dtype=float)
    check(h.ndim == 1 and len(h) > 0 and np.isfinite(h).all(), "invalid heights")
    return [dict(height_m=float(z), views=project(cams, lon_deg, lat_deg, z)) for z in h]


def build(geometry, cams, lon_E, lat_N, half=245):
    """Use wide_stereo classes without replacing its default E007 orbit module."""
    check(tuple(cams) == PIDS and half > 0, "expected E008 pair and positive half span")
    grid = geometry.Grid(lon_E, lat_N)
    point = world(lon_E, lat_N)
    check(grid.r == R and np.linalg.norm(point-grid.point) <= 1e-7 and
          np.linalg.norm(esu(point)-grid.axes) <= 1e-12, "incompatible grid")
    return tuple(geometry.Lines(grid, cams[pid], half=half) for pid in PIDS)
