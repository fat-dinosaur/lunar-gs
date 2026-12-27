"""Frozen ground coordinates only, no image library or values."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/"04_月球数据"
PIDS = ("M188670665RC", "M188684964RC")
WIDTHS = (128, 64, 32, 16)
PHASES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
BASE = np.array([(x, y) for phase in PHASES for y in phase for x in phase], float)


def require(ok, error):
    if not np.all(ok):
        raise ValueError(error)


def grids():
    # Locked E032 prefix: header + only A1/A2.
    with (DATA/"primary_gate/intervals.csv").open("rb", buffering=0) as f:
        data = b"".join(f.readline() for _ in range(121)).replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() ==
            "dc8d54da53dcba10daa01fea6cf21a16a8f6c2f562bce395b6da33f7dace366f", "A gate")
    rows = {(r["group"], int(r["k"])): (float(r["low_m"]), float(r["high_m"]))
            for r in csv.DictReader(data.decode("ascii").splitlines()) if r["half_m"] == "164"}
    out = {}
    for k in range(-7, 8):
        a = max(rows[p, k][0] for p in PIDS)
        b = min(rows[p, k][1] for p in PIDS)
        h = np.unique(np.r_[a, np.arange(np.ceil(2*a), np.floor(2*b)+1)/2, b])
        require(h[0] == a and h[-1] == b and np.diff(h).max() <= .5, "step")
        out[k] = h
    require(sum(map(len, out.values())) == 188813, "height denominator")
    return out, rows


def tilt(cameras, k):
    out = []
    d = np.repeat(np.eye(3), 2, axis=0)*np.tile([1., -1.], 3)[:, None]
    for cam in cameras:
        u, v, _, valid = cam.project(*(d + [0., 256*k, 0.]).T, min_margin=64.)
        require(valid, "trial projection")
        du, dv = ((a[::2] - a[1::2])/2 for a in (u, v))
        require(abs(du[2]) > .4, "trial parallax")
        t = dv - dv[2]/du[2]*du
        require(t[1] > 0., "trial tilt")
        out.append(float(t[0]/t[1]))
    return out


def points(k, width, layout="original", slope=0.):
    """Absolute east, north in m. Indices 0:49 and 49:85 always retain grid ordering."""
    require(k in range(-7, 8) and width in WIDTHS and abs(slope) < 1., "layout domain")
    xy = BASE*width/128
    if layout != "original":
        if layout == "uniform":
            z = np.arange(-6, 7)/12
            rows = (z[::2], z[1::2])
        elif layout == "bands":
            phase = np.array(list("7766677766677"))
            z = (np.r_[0, np.cumsum(1 + (phase[1:] != phase[:-1]))] - 8)/16
            rows = (z[phase == "7"], z[phase == "6"])
        else:
            raise ValueError(layout)
        xy[:, 1] = (1 - abs(slope))*width*np.concatenate(
            [np.repeat(a, len(a)) for a in rows]) - slope*xy[:, 0]
    require(abs(xy) <= width/2, "outside original box")
    xy[:, 1] += 256*k
    return xy
