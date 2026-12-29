"""Restrict NASA POLAR transfers to three archives and five members each."""
import hashlib
import json
from pathlib import Path
import re
import struct

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "04_月球数据/polar_transfer"
CACHE = ROOT / "local/polar_transfer"
BASE = "https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_download/"
TERRAINS = {"T12": "Terrain12_OldCrater", "T05": "Terrain05_MeanDistr", "T06": "Terrain06_Smooth"}
VIEWS = ("A_30", "A_270")
CAL = "stereo.calibration"
NAMES = (CAL,) + tuple(f"{key}_{eye}.png" for key in VIEWS for eye in "LR")
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")
END = struct.Struct("<4s4H2IH")


def require(condition, what):
    if not condition:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", newline="\n", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_text("utf8"))


def take(session, terrain, size, start=None, version=None):
    require(0 < size <= 6_000_000, "range length")
    if start is None:
        require(size == END.size and version is None, "suffix")
        span = f"-{size}"
    else:
        require(0 <= start and start + size <= version["total"], "range offset")
        span = f"{start}-{start+size-1}"
    url = BASE + TERRAINS[terrain] + ".zip"
    headers = {"Range": "bytes=" + span, "Accept-Encoding": "identity"}
    if version is not None:
        headers["If-Match"] = version["etag"]
    with session.get(url, headers=headers, stream=True, timeout=(15, 90),
                     allow_redirects=False) as r:
        h = r.headers
        require(r.status_code == 206, f"{terrain} requires 206, got {r.status_code}")
        require(h.get("Content-Encoding", "identity") == "identity", "encoding")
        total = int(h["Content-Range"].split("/")[-1])
        require(total > 100_000_000 and int(h["Content-Length"]) == size, "length")
        offset = start if start is not None else total - size
        require(h["Content-Range"] == f"bytes {offset}-{offset+size-1}/{total}", "interval")
        actual = dict(url=url, total=total, etag=h["ETag"], modified=h["Last-Modified"])
        require(version is None or actual == version, "archive changed")
        body = r.raw.read(size + 1)
        require(len(body) == size, "truncated range")
        return body, actual


def alias(terrain, member):
    title = TERRAINS[terrain]
    if member == title + "/" + CAL:
        return CAL
    m = re.fullmatch(title + r"/PosA_1500_Loff/Sun_(30|270)/Cam([LR])_([0-9]+)_0256\.png", member)
    if m:
        return f"A_{m[1]}_{m[2]}.png"


def directory(terrain, data, count):
    found = {}
    i = 0
    for _ in range(count):
        sig, _, _, flags, method, _, _, crc, packed, size, n, x, c, disk, _, _, off = CENTRAL.unpack_from(data, i)
        require(sig == b"PK\x01\x02" and disk == 0, "directory header")
        i += CENTRAL.size
        member = data[i:i+n].decode("ascii", "replace")
        i += n + x + c
        name = alias(terrain, member)
        if not name:
            continue
        require(name not in found, f"duplicate {terrain} {name}")
        require(flags & ~0x806 == 0 and method == 8, f"unsupported compression {terrain} {name}")
        limit = 16384 if name == CAL else 6_000_000
        require(0 < packed <= limit and 0 < size <= limit, "unexpected size")
        found[name] = dict(member=member, header=off, flags=flags, compressed=packed,
                           size=size, crc32=f"{crc:08x}")
    require(i == len(data), "directory length")
    require(set(NAMES) == set(found), f"{terrain} missing {sorted(set(NAMES)-set(found))}")
    return {k: found[k] for k in NAMES}


def inspect(session, terrain):
    end, version = take(session, terrain, END.size)
    sig, d1, d2, count, all_count, size, offset, comment = END.unpack(end)
    require(sig == b"PK\x05\x06" and d1 == d2 == comment == 0 and count == all_count, "ZIP layout")
    require(offset + size + END.size == version["total"] and size <= 500_000, "ZIP boundary")
    data, _ = take(session, terrain, size, offset, version)
    entries = directory(terrain, data, count)
    for entry in entries.values():
        name = entry["member"].encode("ascii")
        length = LOCAL.size + len(name)
        pos = entry["header"]
        header, _ = take(session, terrain, length, pos, version)
        sig, _, flags, method, _, _, crc, packed, raw, n, x = LOCAL.unpack_from(header)
        require(sig == b"PK\x03\x04" and method == 8 and flags == entry["flags"], "local header")
        require((packed, raw, f"{crc:08x}") == (entry["compressed"], entry["size"], entry["crc32"]),
                "member metadata")
        require(n == len(name) and header[LOCAL.size:] == name, "member identity")
        entry["start"] = pos + length + x
        require(entry["start"] + packed <= offset, "member boundary")
    return dict(version=version, directory_offset=offset, directory_bytes=size,
                directory_sha256=sha(data), entries=entries)


def index():
    records = {}
    with requests.Session() as session:
        for terrain in TERRAINS:
            records[terrain] = inspect(session, terrain)
            print(terrain, "index OK", flush=True)
    return records


if __name__ == "__main__":
    result = index()
    path = DATA / "ranges.json"
    if path.exists():
        require(result == read(path), "different source index")
    else:
        write(path, result)
