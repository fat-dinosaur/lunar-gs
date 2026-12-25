"""Filter only selected catalog fields. Intersect daily ground track lines locally."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely import from_wkt
from shapely.geometry import LineString, box

from fetch import CACHE

R = 1737.4
DEG = R*math.pi/180.


def ecef(lon, lat):
    lon, lat = map(np.deg2rad, (lon, lat))
    return R*np.stack([np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)], -1)


def rows(path):
    allowed = {"Name", "Image1", "Image2", "centlat", "centlon"}
    with Path(path).open("rb") as f:
        count, header, stride = struct.unpack_from("<IHH", f.read(32), 4)
        keep = {}
        offset = 1
        for _ in range((header-32)//32):
            spec = f.read(32)
            name = spec[:11].rstrip(b"\0").decode("ascii")
            if name in allowed:
                keep[name] = (offset, spec[16])
            offset += spec[16]
        assert offset == stride and set(keep) == allowed
        for n in range(count):
            p = header+n*stride
            f.seek(p)
            if f.read(1) == b"*":
                continue
            row = {}
            for key in keep:
                d, size = keep[key]
                f.seek(p+d)
                row[key] = f.read(size).decode("ascii").strip()
            yield row


def eligible(path):
    sites = []
    for row in rows(path):
        lat, lon = float(row["centlat"]), float(row["centlon"]) % 360
        if abs(lat) > 55. or row["Image1"] == row["Image2"]:
            continue
        if not all(re.fullmatch("M1[0-9]{8,9}", row[k]) for k in ("Image1", "Image2")):
            continue
        pos = ecef(lon, lat)
        distance = min(2*R*np.arcsin(np.linalg.norm(pos-ecef(a, b))/(2*R))
                       for a, b in [(23.47, 0.67), (102.6, 35.9)])
        if distance >= 300.:
            sites.append(dict(name=row["Name"], lon=lon, lat=lat, image1=row["Image1"],
                              image2=row["Image2"], isolation_km=float(distance)))
    return sites


def project(site, x, y):
    dx = (np.asarray(x)-site["lon"]+180)%360-180
    return dx*(DEG*math.cos(math.radians(site["lat"]))), (np.asarray(y)-site["lat"])*DEG


def daily():
    seen = set()
    for file in sorted(CACHE.glob("lalt[0-9][0-9][0-9].json")):
        data = json.loads(file.read_bytes())["ODEResults"]["Products"]["Product"]
        for p in data:
            date = p["LabelURL"].split("/")[-1].split("_")[-1].split(".")[0]
            if date in seen:
                raise ValueError("duplicate day")
            seen.add(date)
            line = from_wkt(p["Footprint_GL_geometry"])
            if line.geom_type != "LineString":
                raise ValueError("unexpected footprint type")
            yield date, np.array(line.coords)
    days = set(re.findall(r'href="([0-9]{8})/"', (CACHE / "root.html").read_text()))
    if seen != days or len(seen) != 168:
        raise ValueError(f"coverage incomplete {len(seen)}, missing {sorted(days-seen)}")


def clip_runs(site, trajectory, indices, date):
    indices = np.sort(indices)
    e, n = project(site, *trajectory[indices].T)
    span = np.hypot(np.diff(e), np.diff(n))
    step = np.diff(n)
    valid = (np.diff(indices) == 1) & (span <= 22) & (np.abs(step) >= 0.5)
    segments = np.flatnonzero(valid)
    split = np.flatnonzero((np.diff(segments) != 1) |
                           (np.diff(np.sign(step[segments])) != 0))+1
    for run in np.split(segments, split):
        if len(run):
            pts = np.r_[run, run[-1]+1]
            yield dict(date=date, indices=indices[pts].tolist(),
                       points=np.column_stack((e[pts], n[pts])).tolist())


def score_lines(lines, region):
    best = {}
    for run in lines:
        line = LineString(run["points"])
        inside = line.intersection(region)
        if inside.is_empty:
            continue
        parts = list(inside.geoms) if hasattr(inside, "geoms") else [inside]
        for seg in parts:
            date = run["date"]
            if seg.length > best.get(date, {}).get("km", 0.):
                best[date] = dict(date=date, km=seg.length, endpts=[seg.coords[0], seg.coords[-1]],
                                  lo=run["indices"][0], hi=run["indices"][-1])
    return sorted(best.values(), key=lambda x: -x["km"])


def cross(path):
    sites = eligible(path)
    tree = cKDTree([ecef(s["lon"], s["lat"]) for s in sites])
    near = defaultdict(list)
    for date, coords in daily():
        subset = np.flatnonzero(np.abs(coords[:, 1]) < 59.)
        points = ecef(*coords[subset].T)
        found = tree.sparse_distance_matrix(cKDTree(points), 68., output_type="coo_matrix")
        for i in np.unique(found.row):
            hits = subset[found.col[found.row == i]]
            near[i].extend(clip_runs(sites[i], coords, hits, date))
    selected = []
    for i, site in enumerate(sites):
        tracks = score_lines(near[i], box(-3.5, -20., 3.5, 20.))
        lengths = [t["km"] for t in tracks if t["km"] >= 18.]
        if not lengths:
            continue
        site.update(days=len(lengths), top=sum(lengths[:3]), tracks=near[i])
        selected.append(site)
    selected.sort(key=lambda s: (-s["days"], -s["top"], abs(s["lat"]), s["name"]))
    print("eligible", len(sites), "with tracks", len(selected))
    (CACHE/"screen.json").write_text(json.dumps(selected), encoding="utf-8")
    for s in selected[:12]:
        print(*(s[k] for k in ("name", "image1", "image2", "days", "top")))


if __name__ == "__main__":
    cross(sys.argv[1])
