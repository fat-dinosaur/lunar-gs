"""Offline view of exactly one registered stereo pair. Run from the worktree root."""
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import spiceypy as sp

from pinned import (HERE, CACHE, ROOT, COMMON, KERNELS, R, SOURCE, require,
                    digest, pinned)

MANIFEST = json.loads(pinned(HERE/"kernels.json",
    "a2c3bf7531155461d0534936cd2ad0fc97c949806612f6620baccc03139062e1"))
LABELS = json.loads(pinned(HERE/"labels.json",
    "9781a5462f1663af9de00695ef99b23a5f464de812a6ca0dd205031098b6eacc"))["pds3"]
pinned(HERE.parent/"reiner_orbit/runtime.py",
       "2b7a4ad603be6f0263953164824c2615aaffc441b51913665b68a905b0f37c97")
sys.path.insert(0, str(HERE.parent))
try:
    from reiner_orbit.runtime import model, world
finally:
    sys.path.pop(0)

CAL = {"MULTIPLI_LINE_ERROR": .0045, "ADDITIVE_LINE_ERROR": 0.,
       "ADDITIONAL_PREROLL": 1024., "CONSTANT_TIME_OFFSET": 0.}


def metadata(pid):
    row = SOURCE["images"][pid]
    path = CACHE/(pid+".xml")
    require(digest(path) == row["sha256"], "PDS4 label")
    root = ET.parse(path).getroot()

    def read(key):
        return root.findtext(".//{*}"+key)

    fixed = dict(version_id="2.0", product_version_id="v1.9", data_quality_id="0",
                 file_name=pid+".IMG", orbit_number=str(row["orbit"]), crosstrack_summing="1",
                 frame_id={"LC": "LEFT", "RC": "RIGHT"}[pid[-2:]], data_type="SignedLSB2",
                 processing_level="Calibrated", file_size=str(5064*(1+2*52224)),
                 object_length="5064", axis_index_order="Last Index Fastest")
    for key, value in fixed.items():
        require(read(key) == value, f"{pid} {key} {read(key)}")
    require({row["source"], pid+".IMG"} <= {a.text for a in root.findall(".//{*}alternate_id")},
            "source id")
    axes = [[a.findtext("{*}"+k) for k in ("sequence_number", "axis_name", "elements")]
            for a in root.findall(".//{*}Axis_Array")]
    require(axes == [["1", "Line", "52224"], ["2", "Sample", "5064"]], "shape")
    for tag, value in [("Header", "0"), ("Array_2D_Image", "5064")]:
        offset = root.find(".//{*}"+tag+"/{*}offset")
        require(offset.text == value and offset.get("unit") == "byte", "offset")
    period = read("line_exposure_duration")
    label = LABELS[pid]
    require(root.find(".//{*}line_exposure_duration").get("unit") == "ms" and
            int(read("line_exposure_code")) == label["code"] and
            abs(float(period) - label["ms"]) <= .5e-6, "line period")
    return dict(PRODUCT_ID=pid, PRODUCT_VERSION_ID="v1.9", LINES="52224", LINE_SAMPLES="5064",
                FRAME_ID=read("frame_id"), CROSSTRACK_SUMMING="1",
                LINE_EXPOSURE_DURATION=period+" <ms>",
                START_TIME=read("start_date_time"), STOP_TIME=read("stop_date_time"),
                SPACECRAFT_CLOCK_START_COUNT=read("spacecraft_clock_start_count"),
                SPACECRAFT_CLOCK_STOP_COUNT=read("spacecraft_clock_stop_count"),
                **{"LRO:SPACECRAFT_CLOCK_PREROLL_COUNT": read("spacecraft_clock_preroll_count")})


def identifiers(site, epoch):
    require(epoch in ("A", "B"), "epoch")
    pids = SOURCE["sites"][site]["pids"]
    return pids[:2] if epoch == "A" else pids[2:]


def kernel_paths(day):
    rows = MANIFEST["dates"][day]
    entries = dict(MANIFEST["common"])
    for kind in ("lrorg", "lrolc"):
        entries[KERNELS[day][kind][0]] = rows[kind]
    bus = rows["lrosc"]["local_ck"]
    entries[bus["file"]] = bus
    require(list(entries)[:-3] == list(COMMON), "common files")
    paths = {}
    for file, row in entries.items():
        path = CACHE/file
        require(digest(path) == row["sha256"], "kernel drift " + file)
        paths[file] = os.path.relpath(path)
        require(paths[file].isascii(), "run from repository root")
    return paths


class Pair(dict):
    """Keep these objects inside the context. CSPICE's kernel pool is process-global."""


@contextmanager
def pair(site, epoch):
    require(Path.cwd() == ROOT and sp.ktotal("ALL") == 0, "need empty pool and repository cwd")
    pids = identifiers(site, epoch)
    day, = {SOURCE["images"][p]["day"] for p in pids}
    head, = {-85600 if p.endswith("LC") else -85610 for p in pids}
    curves = {pid: metadata(pid) for pid in pids}
    paths = kernel_paths(day)
    cameras = Pair()
    cameras.model, cameras.metadata, cameras.paths, cameras.day = model(sp, curves), curves, paths, day
    try:
        for path in paths.values():
            sp.furnsh(path)
        # Project timing convention, absent in the pinned LROC IK. Never change the IK.
        for key, value in CAL.items():
            name = f"INS{head}_{key}"
            try:
                require(float(sp.gdpool(name, 0, 1)[0]) == value, "time conflict")
            except sp.utils.exceptions.NotFoundError:
                sp.pdpool(name, [value])
        for pid in pids:
            c = cameras.model.NAC(pid)
            c.pose = lru_cache(maxsize=1024)(c.pose)
            cameras[pid] = c
        yield cameras
    finally:
        for c in cameras.values():
            c.pose.cache_clear()
        cameras.clear()
        curves.clear()
        sp.kclear()


def coordinates(site, east, north):
    """The standard latitude in the catalog projection differs from the box center."""
    box = SOURCE["sites"][site]
    lon, lat = box["center"]
    return (lon + np.rad2deg(np.asarray(east)/(R*np.cos(np.deg2rad(box["latitude"])))),
            lat + np.rad2deg(np.asarray(north)/R))


def locate(c, p):
    """Return raw (sample, line), and margin in px. Missing or far side -> None."""
    p = np.asarray(p, dtype=float)
    require(p.shape == (3,) and np.isfinite(p).all() and abs(np.linalg.norm(p)-R) <= 11000.00001,
            "artificial shell coordinates")
    try:
        u, v = c.project(p)
    except ValueError:
        return None
    require(np.isfinite([u, v]).all(), "nonfinite projection")
    if (c.pose(v)[0]-p)@p <= 0.:
        return None
    margin = min(u-(c.span[0]-.5), c.span[1]-.5-u, v+.5, c.nl-.5-v)
    return u, v, margin
