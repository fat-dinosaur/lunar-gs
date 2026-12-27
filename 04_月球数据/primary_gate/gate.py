"""Lightweight checked readers for the published support table. Standard library only."""
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import floor
from pathlib import Path
from typing import NamedTuple

_HERE = Path(__file__).resolve().parent


def _read(name, digest):
    data = (_HERE/name).read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != digest:
        raise ValueError("geometry record changed: "+name)
    return data.decode("ascii")


_AUDIT = json.loads(_read("audit.json",
    "f7d96e1fd7514c83b2d7470b0d34b655464546f955affda8558955b47239a6e9"))


def _rows(name):
    return csv.DictReader(_read(name, _AUDIT["csv_sha256_lf"][name]).splitlines())


_LIMITS = {(r["group"], int(r["half_m"]), int(r["k"])): (float(r["low_m"]), float(r["high_m"]))
           for r in _rows("intervals.csv")}
_BOXES = {(r["pid"], int(r["k"]), r["band"]): r for r in _rows("native.csv")}
_K = range(-7, 8)


class Mask(NamedTuple):
    supported: int
    rejected: int
    unresolved: int


class Box(NamedTuple):
    u_start: int
    u_stop: int
    v_start: int
    v_stop: int


def limits(group="A", half_m=164, k=None):
    """Closed inner h interval in m, for all fifteen windows or a specified k."""
    if k is None:
        bounds = [limits(group, half_m, i) for i in _K]
        return max(a for a, _ in bounds), min(b for _, b in bounds)
    if (group, half_m, k) not in _LIMITS:
        raise ValueError("unknown scene/group, half width or window")
    return _LIMITS[group, half_m, k]


def masks(low_m, high_m=None, *, group="A", half_m=164):
    """Support for the whole requested height interval. Bit 0 is window k=-7."""
    a = Fraction(float(low_m))
    b = a if high_m is None else Fraction(float(high_m))
    if not -11000 <= a <= b <= 11000:
        raise ValueError("invalid radial range")
    yes = no = pending = 0
    for k in _K:
        left, right = limits(group, half_m, k)
        bit = 1 << (k+7)
        if left <= a and b <= right:
            yes |= bit
        elif a <= left-.25 or b >= right+.25:
            no |= bit
        else:
            pending |= bit
    return Mask(yes, no, pending)


def native_box(pid, k, band="own"):
    """Half-open union bounding box for re-centred chips over the full pressure square."""
    if (pid, k, band) not in _BOXES:
        raise ValueError("unknown scene, window or band")
    r = _BOXES[pid, k, band]
    return Box(int(r["u_floor_min"])-47, int(r["u_floor_max"])+49,
               int(r["v_floor_min"])-47, int(r["v_floor_max"])+49)


def chip(pid, u, v):
    """Exact 96×96 integer bounds for a given native centre; NOT the 64 px gate."""
    if pid not in _AUDIT["cameras"]:
        raise ValueError("unknown scene")
    lo, hi = (40, 5040) if pid.endswith("LC") else (24, 5024)
    i, j = floor(u)-47, floor(v)-47
    if not (lo <= i <= hi-96 and 0 <= j <= 52224-96):
        raise ValueError("chip outside science area")
    return Box(i, i+96, j, j+96)
