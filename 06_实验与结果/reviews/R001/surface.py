"""Offline, read-only R001 checks on Apollo 11 rasters and LOLA RDR window bytes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "04_月球数据"
R = 1737400.
LM = (4135, 637)
SITES = (("North", 1665, 385), ("LM", *LM), ("South", 5683, 385))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(path, h):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == h, path)


def report(data):
    def cast(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    print(json.dumps(data, indent=2, allow_nan=False, default=cast))


def rmse(z):
    return np.sqrt(np.mean(z**2))


def nodal(z, r, c):
    """Require all four source centers even on exact nodes. Missing data are NaN."""
    i, j = np.floor(r).astype(int), np.floor(c).astype(int)
    edge = (i < 0) | (j < 0) | (i+1 >= z.shape[0]) | (j+1 >= z.shape[1])
    sampled = map_coordinates(z, [r, c], order=1, mode="constant", output=np.float64, cval=np.nan)
    sampled[edge] = np.nan
    return sampled, edge


def eqc(lon, lat):
    return np.radians(lon-180)*R*np.cos(np.deg2rad(1)), np.radians(lat)*R


def terrain(folder):
    files = read(DATA/"apollo11/manifest.json")["files"]
    for item in files:
        verify(folder/Path(item["path"]).name, item["sha256"])
    with rasterio.open(folder/"NAC_DTM_APOLLO11_E008N0234.IMG") as d, \
            rasterio.open(folder/"NAC_DTM_APOLLO11_CONF.IMG") as quality:
        check(d.shape == quality.shape and d.transform == quality.transform, "A grid")
        q = quality.read(1)
        z = d.read(1, masked=True).filled(np.nan)
        z[(q < 10) | (q > 14)] = np.nan
        t = ~d.transform

    def sample(east, north):
        c, r = t*(east, north)
        return nodal(z, r-0.5, c-0.5)
    return sample


def tile(ds, j, i):
    j0, i0 = int(j.min()), int(i.min())
    check(j0 >= 0 and i0 >= 0 and j.max() < ds.width and i.max() < ds.height, "window bounds")
    w = Window(j0, i0, int(j.max())-j0+1, int(i.max())-i0+1)
    return ds.read(window=w)[:, i-i0, j-j0]


def ifp(folder, code, std, meridian, east, north):
    """Use the closed-form spherical north polar stereographic projection."""
    lon = np.radians(180-meridian) + east/(R*np.cos(np.deg2rad(1)))
    rho = R*(1+np.sin(np.radians(std)))*np.tan(np.pi/4 - north/(2*R))
    x, y = rho*np.sin(lon), -rho*np.cos(lon)
    prefix = "NAC_IFPASP_" + code + "_1_"
    with rasterio.open(folder/(prefix+"DEM.TIF")) as d, \
            rasterio.open(folder/(prefix+"GOODPIXEL.TIF")) as q:
        check(d.crs == q.crs and d.dtypes[0] == "int16", "IFPASP")
        c, r = ~d.transform*(x, y)
        c, r = c-0.5, r-0.5
        z = np.zeros_like(c)
        for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
            i, j = np.floor(r).astype(int)+di, np.floor(c).astype(int)+dj
            v = tile(d, j, i)[0]
            u, w = ~q.transform*(d.transform*(j+0.5, i+0.5))
            gray = np.all(tile(q, np.floor(u).astype(int), np.floor(w).astype(int)) == 200, axis=0)
            z += np.where(gray & (v != d.nodata), v*(1-abs(r-i))*(1-abs(c-j)), np.nan)
    return z


def windows(folder, sample):
    tab = DATA/"apollo11/results"
    ref = {(r["region"], r["diff"]): r for r in rows(tab/"differences.csv") if r["mode"] == "quality"}
    result = {}
    for label, r0, c0 in SITES:
        r, c = np.mgrid[-20:276, -20:276]
        x, y = -4748754 + 4*(c0+c+0.5), 37496 - 4*(r0+r+0.5)
        z = dict(A=sample(x, y)[0],
                 B=ifp(folder, "00775N023427", 0.77498775, 23.42689475, x, y),
                 C=ifp(folder, "00674N023417", 0.674227, 23.41671925, x, y))
        valid = (r >= 0) & (r < 256) & (c >= 0) & (c < 256)
        for grid in z.values():
            valid &= np.isfinite(grid)
        result[label] = dict(n=valid.sum())
        for pair in ["B-A", "C-A", "C-B"]:
            e = (z[pair[0]]-z[pair[2]])[valid]
            row = ref[label, pair]
            check(e.size == int(row["n"]), label+pair)
            values = [np.median(e), rmse(e)]
            np.testing.assert_allclose(values, [float(row[k]) for k in ("median_m", "rmse_m")],
                                       atol=1e-6, rtol=0)
            result[label][pair+"_median_rmse_m"] = values
        if label != "LM":
            continue
        # Treat the published transforms as fixed. No refit in any window.
        all_rows = rows(tab/"alignment.csv") + rows(tab/"lm_halves.csv")
        post = {}
        for row in all_rows:
            if (row["region"], row["mode"], row["diff"]) != ("LM", "quality", "C-A"):
                continue
            rr = r[valid]+20-float(row["sample_north_m"])/4
            cc = c[valid]+20+float(row["sample_east_m"])/4
            diff = nodal(z["C"], rr, cc)[0]-z["A"][valid]-float(row["subtract_m"])
            check(np.isfinite(diff).sum() == int(row["n_test"]), "alignment support")
            np.testing.assert_allclose(rmse(diff[np.isfinite(diff)]), float(row["xyz_rmse_m"]), atol=1e-6)
            post[row.get("control", "full")] = diff
        common = np.all(np.isfinite(list(post.values())), axis=0)
        result[label]["C-A_fixed_transforms"] = dict(n=common.sum(),
            common_rmse_m={k: rmse(v[common]) for k, v in post.items()})
    return result


def rdr(folder, sample):
    """Reinterpret 64 little-endian words per frame. Do not use derived points.csv."""
    tab = DATA/"altimetry"
    manifest = rows(tab/"manifest.csv")
    by_orbit = {int(r["orbit"]): r for r in rows(tab/"windows.csv")}
    batches, kernels = [], {}
    for item in manifest:
        path = folder/Path(item["stem"]).name
        lab, dat = path.with_suffix(".lbl"), path.with_suffix(".dat")
        verify(lab, item["label_sha256"])
        verify(dat, item["range_sha256"])
        text = lab.read_text(encoding="ascii")
        orbit = int(item["orbit"])
        check(int(re.search(r"ORBIT_NUMBER\s*=\s*(\d+)", text)[1]) == orbit and
              "MEAN EARTH/POLAR AXIS OF DE421" in text, "RDR label")
        raw = np.fromfile(dat, dtype="<u4").reshape(int(item["records"]), 64)
        s = raw[:, 10:60].reshape(-1, 5, 10)
        lon, lat, rad, rng = np.moveaxis(s[:, :, :4], 2, 0)
        flags = s[:, :, -1]
        degree = np.degrees((raw[:, 60] & 65535)/20000)
        box = (233700000 <= lon) & (lon <= 235100000) & (3100000 <= lat) & (lat <= 12400000)
        good = box & ((flags & 0x4ff) == 0) & (rad.view("<i4") > 0) & (rng > 0) & (rng != 0xffffffff)
        good &= ((raw[:, 0] != 0xffffffff) & ((raw[:, 60] & 65535) != 65535))[:, None]
        i, j = np.where(good)
        expected = by_orbit[orbit]
        check((int(expected["inside"]), int(expected["valid"])) == (box.sum(), len(i)), orbit)
        if not len(i):
            continue
        kernels[orbit] = re.findall(r'"([^"]+GRGM[^"]+\.bsp)"', text, re.I)
        batches.append(np.column_stack([np.full(i.size, orbit), int(item["first_record"])+i, j+1,
                       lon[good]/1e7, lat[good]/1e7, rad[good]/1000, degree[i]]))
    points = np.concatenate(batches)
    orb, rec, spot, lon, lat, rad, off = points.T
    check(len(np.unique(points[:, :3], axis=0)) == len(points), "duplicate RDR key")
    z, edge = sample(*eqc(lon, lat))
    ok = np.isfinite(z)
    e = z - (rad-R)
    same = np.isin(orb, [7293, 7294])
    groups = dict(all=np.ones(len(orb), dtype=bool), same_nac=same, other_orbit=~same,
                  le_2deg=off <= 2, gt_2deg=off > 2)
    groups.update({str(int(o)): orb == o for o in np.unique(orb)})
    stats = {}
    for row in rows(tab/"metrics.csv"):
        name = row["group"]
        keep = groups[name] & ok
        d = e[keep]
        check((int(row["valid"]), int(row["used"]), int(row["frames"])) ==
              (groups[name].sum(), len(d), len(np.unique(points[keep, :2], axis=0))), name)
        if d.size:
            values = [d.mean(), np.median(d), np.abs(d).mean(), rmse(d), np.percentile(np.abs(d), 95)]
            np.testing.assert_allclose(values, [float(row[k]) for k in
                ("bias_m", "median_m", "mae_m", "rmse_m", "p95_abs_m")], atol=5.1e-5, rtol=0)
            stats[name] = values
    orbits = [v[0] for name, v in stats.items() if name.isdigit() and int(name) not in [7293, 7294]]
    result = dict(windows=len(manifest), valid=len(e), edge=edge.sum(), used=ok.sum(),
                  frames=len(np.unique(points[ok, :2], axis=0)), rows_verified=len(groups),
                  all_bias_rmse_m=[stats["all"][0], stats["all"][3]],
                  other_pooled_bias_m=stats["other_orbit"][0], other_n_orbits=len(orbits),
                  other_orbit_bias_range_m=[min(orbits), max(orbits)],
                  other_mean_abs_orbit_bias_m=np.mean(np.abs(orbits)),
                  other_mean_signed_orbit_bias_m=np.mean(orbits),
                  rdrv1_spk_7293_7294=[kernels[o] for o in (7293, 7294)])
    return result, points, ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--a11", type=Path, required=True)
    parser.add_argument("--rdr", type=Path, required=True)
    args = parser.parse_args()
    sample = terrain(args.a11)
    report(dict(rasterio=rasterio.__version__, windows=windows(args.a11, sample),
                lola=rdr(args.rdr, sample)[0]))
