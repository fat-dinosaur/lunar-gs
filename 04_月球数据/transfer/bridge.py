"""Inputs for the orbit API. No SPICE calls, kernel management or Apollo constants."""
import json
from math import floor

import numpy as np
from pyproj import Transformer
import rasterio

from data import CONF, DATA, DTM, HERE, VIEWS, check, read_csv, require, verify
from matches import strip
from terrain import GEO

RIGHT = tuple(VIEWS)
SCENES = {row["PRODUCT_ID"]: row for row in read_csv("scenes.csv")}


def read_iof(pid):
    """Return (first full-image line, I/F array with NaNs). Raw orientation."""
    row, = [m for m in read_csv("strips.csv") if m["product"] == pid]
    first, dn = strip(pid)
    require(int(row["first_line"]) == first and int(row["stop_line"]) == first+len(dn), pid)
    image = dn.astype(np.float32)*float(row["scale_iof"])
    image[dn < -32752] = np.nan
    return first, image


class Terrain:
    """A.height(lat, lon) in meters over the 1737400 m sphere, or None."""

    def __init__(self):
        inputs = {m["name"]: m for m in read_csv("downloads.csv")}
        self.sha256 = {}
        for name in (DTM, CONF):
            check(DATA/name, inputs[name])
            self.sha256[name] = inputs[name]["sha256"]
        with rasterio.open(DATA/DTM) as height, rasterio.open(DATA/CONF) as conf:
            require(height.shape == conf.shape and height.crs == conf.crs
                    and height.transform == conf.transform, "DTM/CONF mismatch")
            self.project = Transformer.from_crs(GEO, height.crs, always_xy=True)
            self.grid = ~height.transform
            self.z, self.q = height.read(1), conf.read(1)

    def height(self, lat, lon):
        x, y = self.grid * self.project.transform(lon, lat, errcheck=True)
        x, y = x-.5, y-.5
        i, j = floor(y), floor(x)
        if not (0 <= i < self.z.shape[0]-1 and 0 <= j < self.z.shape[1]-1):
            return None
        z, q = self.z[i:i+2, j:j+2], self.q[i:i+2, j:j+2]
        if not np.all(np.isfinite(z) & (z > -1e20) & (q >= 10) & (q <= 14)):
            return None
        u, v = x-j, y-i
        return float(np.array([1-v, v]) @ z @ np.array([1-u, u]))


def selfcheck():
    verify()
    require(tuple(SCENES) == RIGHT, "scene order")
    roi = json.loads((HERE/"audit.json").read_text(encoding="utf-8"))["terrain"]
    ties, tracks = read_csv("tie_points.csv"), read_csv("joint_tracks.csv")
    n = 0
    for pid in RIGHT:
        first, image = read_iof(pid)
        xy = [(r["sample"+s], r["line"+s]) for r in ties for s in ("1", "2") if r["view"+s] == pid]
        xy += [(r[pid+"_sample"], r[pid+"_line"]) for r in tracks]
        for x, y in xy:
            i, j = floor(float(y)+.5)-first, floor(float(x)+.5)
            require(0 <= i < len(image) and 24 <= j < 5024 and np.isfinite(image[i, j]), pid)
        n += len(xy)
    require(n == 2*len(ties)+4*len(tracks), "incomplete observations")
    print(n, "observations inside valid CDR strips")
    t = Terrain()
    require(t.height(0, 0) is None, "outside DTM")
    i, j, side = roi["row0"], roi["col0"], roi["side_px"]
    w, s, e, north = roi["bbox_wsen_deg"]
    counts = [0, 0]
    for y in range(0, side, 8):
        for x in range(0, side, 8):
            lat, lon = north-(y+.75)*(north-s)/side, w+(x+.75)*(e-w)/side
            a = t.height(lat, lon)
            q = t.q[i+y:i+y+2, j+x:j+x+2]
            if np.all((10 <= q) & (q <= 14)):
                z = t.z[i+y:i+y+2, j+x:j+x+2]
                expected = np.sum(z * np.array([[9, 3], [3, 1]]))/16
                require(a is not None and abs(a-expected) < 1e-5, "bilinear height")
                counts[0] += 1
            else:
                require(a is None, "quality rejection")
                counts[1] += 1
    require(min(counts) > 0, "insufficient coverage of test cases")
    print("Terrain checks (accepted, masked):", counts)


if __name__ == "__main__":
    selfcheck()
