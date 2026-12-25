"""Read existing pushbroom code and verified kernels. Run in a fresh CPU process."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent / "transfer"
NEW = ROOT / "local/transfer_orbit"
RULES = json.loads((HERE / "protocol.json").read_text(encoding="utf8"))
DEV, SEAL = RULES["development"], RULES["sealed"]
PIDS = DEV["views"]
PAIRS = {"2011": PIDS[:2], "2010": PIDS[2:]}
R = RULES["radius_m"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def setup(shared, fetch=False):
    shared = shared.resolve()
    require(digest(HERE/"protocol.json") ==
            "fbcf1e685133d96fc3b3b6eb083c823c5fbe7592d1b9af2551cc6701cd0c649c", "protocol changed")
    orbit = shared/"04_月球数据/orbit"
    # Only read the two modules. Permit Git's CRLF conversion for .py files.
    for name, expected in SOURCES.items():
        data = (orbit/name).read_bytes()
        require(expected in {hashlib.sha256(data).hexdigest(),
                             hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}, name)
    pkg = shared/"local/pkg/Lib/site-packages"
    if (pkg/"spiceypy").is_dir():
        sys.path.append(str(pkg))
    pb = module("_gb_pushbroom", orbit/"pushbroom.py")
    dl = module("_gb_fetch", orbit/"fetch_spice.py")
    pb.SCENES = {r["PRODUCT_ID"]: r for r in rows(PREV/"scenes.csv")}
    require(list(pb.SCENES) == PIDS and pb.FRAME == RULES["frame"] and pb.R0 == R, "camera metadata")
    require(not pb.sp.ktotal("ALL"), "use a new process with an empty CSPICE kernel pool")
    inventory = rows(HERE/"kernels.csv")
    require(len(inventory) == len(set(m["filename"] for m in inventory)) == 18, "kernel inventory")
    files = []
    for item in inventory:
        name = item["filename"]
        require(Path(name).name == name, name)
        choices = [d/name for d in (NEW, shared/"local/transfer_orbit", shared/"local/orbit")]
        path = next((f for f in choices if f.is_file()), NEW/name)
        if not path.exists() and fetch:
            NEW.mkdir(exist_ok=True, parents=True)
            dl.download(path, item)
        dl.check(path, item)
        files.append((item["solution"], path))
    data = ROOT/"local/transfer"
    if not (data/(PIDS[0]+".lbl")).exists():
        data = shared/"local/transfer"
    pb.verify_labels(data)
    print("Verified kernels, labels and camera code", flush=True)
    return pb, files, data


@contextmanager
def cameras(pb, files, solution):
    sp = pb.sp
    require(sp.ktotal("ALL") == 0, "nonempty kernel pool")
    try:
        for group, path in files:
            if group not in ("both", solution):
                continue
            relative = os.path.relpath(path)
            require(relative.isascii(), "Run at repository root for an ASCII kernel path")
            sp.furnsh(relative)
        require(sp.ktotal("ALL") == 16, "incomplete loading")
        yield {pid: pb.NAC(pid) for pid in PIDS}
    finally:
        sp.kclear()


def strips(data, pids=PIDS):
    table = {r["product"]: r for r in rows(PREV/"strips.csv")}
    loaded = {}
    for pid in pids:
        row = table[pid]
        lo, stop = int(row["first_line"]), int(row["stop_line"])
        name = f"{pid}.{lo}.{stop-lo}.raw"
        item, = [m for m in rows(PREV/"downloads.csv") if m["name"] == name]
        require(digest(data/name) == item["sha256"], name)
        loaded[pid] = (lo, np.memmap(data/name, mode="r", dtype="<i2", shape=(stop-lo, 5064)))
    return table, loaded


def valid(strip, uv):
    lo, raw = strip
    j, i = np.floor(uv).astype(int)
    i -= lo
    return (24 <= j < 5023 and 0 <= i < len(raw)-1
            and bool((raw[i:i+2, j:j+2] >= -32752).all()))


SOURCES = {
    "pushbroom.py": "fae6d99e6a6b0a9e9ee0164fae3f5a961eb9d5eba661104160a09eed0ab00fbb",
    "fetch_spice.py": "ff5641237971a588e06d0ab4ae22fc22f6a769d2a4d79de802fe200ef7fcd1c6",
}
