"""Fixed public metadata snapshots only. Never access a checkout's private cache."""
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import subprocess
from typing import NamedTuple


GEOMETRY = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65:04_月球数据/next_region/"
CUSTODY = "411c75d4ea2e1b737aa1ab6463e9c1b9cf85374a:04_月球数据/next_rdr/"
PINS = {
    "spots.csv": (GEOMETRY, "89f226bd9ac83dfa844916dd7b60cb963b553b99b3257b5d1277257369f6e8b3"),
    "edges.csv": (GEOMETRY, "7403379c9e0c81538ced0111ed50676f29069d68d4fa1c28a36a95ddc87c1284"),
    "matches.csv": (CUSTODY, "b2c62a03e93f379c3b9d3541fcb11ea88fe7a485389e45f257c4f9222578a517"),
    "archive.csv": (CUSTODY, "9920f2e6dcf06b48dff391f48dd57742d46e819b6ebbe15ad986dcb3966b3ea2"),
}


class Spot(NamedTuple):
    window: str
    key: str
    base: int
    slot: int
    met: int
    tick: int
    lon: int
    lat: int
    flag: int
    angle: int


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _table(name):
    prefix, token = PINS[name]
    data = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob", prefix+name],
                                   cwd=Path(__file__).resolve().parents[2],
                                   env=os.environ | {"GIT_NO_LAZY_FETCH":"1", "GIT_TERMINAL_PROMPT":"0"})
    need(sha256(data).hexdigest() == token, "public_digest")
    return csv.DictReader(StringIO(data.decode("ascii")))


def _angle(text):
    d = Decimal(text) * 10**7
    need(d == int(d), "coordinate_precision")
    return int(d)


def load_public():
    windows, spans, records = [], {}, set()
    for w in _table("archive.csv"):
        name = w["window"]
        o, first, last, n = (int(w[k]) for k in ("orbit","first_record","last_record","nbytes"))
        wo, seq, count = map(int, name.split("-"))
        need(name not in spans and wo == o and 1 <= count == last-first+1 <= 3
             and n == count*256 and first >= 1 and int(w["byte_start"]) == (first-1)*256
             and int(w["byte_end"]) == last*256-1, "window_identity")
        spans[name] = o, seq, first, count
        records.update((o, r) for r in range(first, last+1))
        windows.append((name, n, w["sha256"]))
    need(len(windows) == 436 and len(records) == 1015 and sum(w[1] for w in windows) == 259840,
         "window_count")

    spots, ids, used, clocks = [], {}, set(), {}
    for x, m in zip(_table("spots.csv"), _table("matches.csv"), strict=True):
        name, key = x["window"], x["local_id"]
        o, seq, first, count = spans[name]
        orbit, met, tick, slot = map(int, x["clock_key"].split("/"))
        j = int(m["record_in_window_0"])
        r = first+j
        need(orbit == o == int(m["orbit"]) and 0 <= j < count and int(m["record"]) == r
             and 1 <= slot == int(m["spot"]) <= 5 and name == m["window"]
             and key == m["local_id"] == f"{o}/{seq+j}/{slot}" and m["key"] == f"{o}/{r}/{slot}"
             and x["clock_key"] == m["clock_key"] and key not in ids and m["key"] not in used,
             "spot_identity")
        flag, angle = int(m["flag_u32"]), int(m["off_u16"])
        need(not flag & 0x4ff and 0 <= angle <= 698, "registered_quality")
        need(clocks.setdefault((o, r), (met, tick, angle)) == (met, tick, angle), "split_firing")
        used.add(m["key"])
        ids[key] = len(spots)
        spots.append(Spot(name, key, j*256, slot, met, tick, _angle(x["lon_e"]), _angle(x["lat_n"]),
                          flag, angle))
    need(len(spots) == 3148 and clocks.keys() == records, "spot_count")

    edges, same = [], 0
    for e in _table("edges.csv"):
        i, j = ids[e["a"]], ids[e["b"]]
        a, b = spots[i], spots[j]
        kind = "same" if a.base == b.base else "cross"
        need(a.window == b.window == e["window"] and (a.base, a.slot) < (b.base, b.slot)
             and e["kind"] == kind, "edge_identity")
        edges.append((i, j))
        same += kind == "same"
    need(len(edges) == len(set(edges)) == 10749 and same == 4202, "edge_count")
    return tuple(windows), tuple(spots), tuple(edges)
