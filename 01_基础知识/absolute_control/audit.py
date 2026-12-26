"""Apollo 11 control-point audit. Read project inputs only. No optimizer or registration."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import CRS, Transformer
import rasterio

import controls as ct
import stereo

HERE = Path(__file__).resolve().parent
BASE = HERE/"results.json"
CSV = HERE/"spot_checks.csv"
PIDS = list(ct.PICKS)
R0 = 1737400.0


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stats(values):
    x = np.asarray(values)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("missing or invalid statistics")
    q = np.percentile(x, [10, 50, 90])
    return dict(n=len(x), p10=q[0], median=q[1], p90=q[2], mean=x.mean(),
                mad=np.median(abs(x-q[1])), rms=np.sqrt(np.mean(x*x)))


def sample_b(root, ll):
    """Read the integer ASP DEM and its separate RGB mask at four DEM cell centers."""
    prefix = "NAC_IFPASP_00775N023427_1"
    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(root/(prefix+"_DEM.TIF")) as dem, \
            rasterio.open(root/(prefix+"_GOODPIXEL.TIF")) as mask:
        if dem.crs != mask.crs or dem.nodata != -32767:
            raise ValueError("B grid mismatch")
        project = Transformer.from_crs(CRS.from_proj4("+proj=longlat +R=1737400"),
                                       dem.crs, always_xy=True)
        heights = []
        for lat, lon in ll:
            x, y = (~dem.transform) * project.transform(lon, lat)
            col, row = int(np.floor(x-0.5)), int(np.floor(y-0.5))
            block = dem.read(1, window=((row, row+2), (col, col+2)))
            if block.shape != (2, 2) or (block == dem.nodata).any():
                heights.append(np.nan)
                continue
            xy = [dem.transform*(col+i+.5, row+j+.5) for i in (0, 1) for j in (0, 1)]
            rgb = np.stack(list(mask.sample(xy)))
            if not np.all(rgb == 200):
                heights.append(np.nan)
                continue
            dx, dy = x-col-.5, y-row-.5
            heights.append(np.array([1-dy, dy]) @ block @ np.array([1-dx, dx]))
        return np.array(heights)


def measure(pb, cams, obs):
    first, second = [cams[k] for k in PIDS]
    result = []
    for u, v, s, l in obs:
        xyz, gap, angle = pb.triangulate(first.ray(u, v), second.ray(s, l))
        lat, lon, radius = pb.geographic(xyz)
        result.append([lat, lon, radius - R0, gap, angle])
    return np.asarray(result).T


def sample_a(terrain, lat, lon):
    return np.array([terrain.height(a, b) for a, b in zip(lat, lon)], dtype=float)


def control_mask(terrain, pb, xyz):
    lat, lon, _ = pb.geographic(xyz)
    scale = R0/2.0000000000006
    i = int(np.floor(18747.5-scale*np.radians(lat)))
    j = int(np.floor(2374376.5+scale*np.radians(lon-180)*np.cos(np.radians(1))))
    return dict(row0=i, col0=j, conf=terrain.q[i:i+2, j:j+2].tolist())


def raw_points(altimetry, cache):
    """Decode public RDR windows offline. The loader refuses missing files with session=None."""
    sys.path.insert(0, str(altimetry))
    import lola
    saved = lola.CACHE
    points = []
    try:
        lola.CACHE = cache
        for meta in rows(altimetry/"manifest.csv"):
            pts, _ = lola.decode(meta, lola.records(None, meta))
            for p in pts:
                for key in ("orbit", "record", "spot"):
                    p[key] = str(p[key])
            points.extend(pts)
    finally:
        lola.CACHE = saved
    if len(points) != len({stereo.site_id(p) for p in points}):
        raise ValueError("duplicate RDR key")
    return points


def lola_check(centers, terrain, lat, lon):
    coords = []
    by_orbit = {}
    for row in centers:
        coords.append([row["lat_n"], row["lon_e"]])
        a = terrain.height(row["lat_n"], row["lon_e"])
        if a is None:
            continue
        by_orbit.setdefault(row["orbit"], []).append(a-float(row["h_m"]))
    medians = [np.median(v) for v in by_orbit.values()]
    xy = np.column_stack((lat, lon))
    angular = np.radians(xy[:, None] - np.array(coords)[None, :])
    planar = angular * [R0, R0*np.cos(np.radians(.67344))]
    distances = np.linalg.norm(planar, axis=2)
    return dict(n_centers=len(coords), n_rr=len(lat), nearest_center_m=distances.min(),
                rr_within_5m=int((distances.min(axis=1) <= 5).sum()),
                spot_equal=stats(sum(by_orbit.values(), [])), orbit_median_equal=stats(medians),
                orbits={k: dict(n=len(v), median_m=np.median(v)) for k, v in by_orbit.items()})


def horizontal(terrain, lat, lon, height, a):
    """Prescribed shifts of the DTM query only. Metric shifts on the map plane."""
    scale = R0*np.pi/180
    out = {}
    for m in (1, 5, 10):
        out[str(m)] = {}
        for side, dx, dy in [("E", m, 0), ("W", -m, 0), ("N", 0, m), ("S", 0, -m)]:
            other = sample_a(terrain, lat+dy/scale, lon+dx/(scale*np.cos(np.radians(1))))
            ok = np.isfinite(a+other)
            shift = (a-other)[ok]
            out[str(m)][side] = dict(n=int(ok.sum()), median_shift_m=np.median(shift),
                                     median_before_m=np.median((height-a)[ok]),
                                     median_after_m=np.median((height-other)[ok]),
                                     p90_abs_shift_m=np.percentile(abs(shift), 90))
    return out


def run(root, local):
    dataset = root/"04_月球数据"
    orbit = dataset/"orbit"
    sys.path.insert(0, str(orbit))
    import pushbroom as pb
    import recompute as rm
    import fetch_spice
    np.testing.assert_array_equal(pb.LRRR, ct.ME)
    if pb.FRAME != "MOON_ME_DE421" or pb.R0 != R0:
        raise ValueError("frame or radius changed")
    fetch_spice.inventory(local/"orbit")
    pb.verify_labels(local/"imagery")
    terrain = rm.Terrain(local/"a11")
    tie_file = dataset/"imagery"/"tie_points.csv"
    checks = orbit/"results"/"grail_points.csv"
    strip_file = dataset/"imagery"/"strips.csv"
    points = raw_points(dataset/"altimetry", local/"altimetry")
    inputs = [tie_file, checks, strip_file, dataset/"altimetry"/"manifest.csv", dataset/"altimetry"/"lola.py",
              orbit/"pushbroom.py", orbit/"scenes.csv",
              orbit/"kernels.csv", orbit/"recompute.py"]
    inputs += [local/"a11"/("NAC_IFPASP_00775N023427_1_"+ext+".TIF") for ext in ("DEM","GOODPIXEL")]
    inputs += [local/"a11"/(p+"_README.TXT") for p in ("NAC_DTM_APOLLO11", "NAC_IFPASP_00775N023427_1")]
    info = {p.name: digest(p) for p in inputs}
    info["a11_altimetry_manifest.csv"] = info.pop("manifest.csv")
    info.update(terrain.sha256)
    strips = {r["product"]: r for r in rows(strip_file)}
    imgs = {p: ct.read_strip(local/"imagery", p, strips[p]) for p in PIDS}
    info.update({p+"_strip": strips[p]["sha256"] for p in PIDS})
    data = dict(sha256=info)
    ties = [r for r in rows(tie_file) if [r["view1"], r["view2"]] == PIDS]
    obs = np.array([[float(row[k]) for k in ("sample1", "line1", "sample2", "line2")] for row in ties])
    expected = [r for r in rows(checks) if [r["view1"], r["view2"]] == PIDS]
    if len(ties) != 106 or len(expected) != 106:
        raise ValueError("fixed pair sample changed")
    with pb.camera_set(local/"orbit", solution="grail") as cams:
        rm.coverage_check(cams)
        data["target"] = ct.landmark(pb, cams, imgs, terrain.height)
        data["sweep"], detail, centers = stereo.sweep(pb, cams, imgs, points, terrain, stats)
        lat, lon, height, gap, angle = measure(pb, cams, obs)
        a = sample_a(terrain, lat, lon)
        valid = np.isfinite(a)
        previous = np.array([float(r["minus_dtm_m"] or "nan") for r in expected])
        np.testing.assert_allclose(height-a, previous, rtol=0, atol=1e-7, equal_nan=True)
        mean_tide = np.mean([v["total_enu_m"] for v in data["target"]["views"].values()], axis=0)
        locations = dict(table4=ct.ME, static=ct.ME + ct.BASIS @ ct.PERMANENT, instant=ct.ME + ct.BASIS @ mean_tide,
                         peak=ct.ME + ct.BASIS @ data["target"]["peak"]["enu_from_table4_m"])
        other_grid = sample_b(local/"a11", [pb.geographic(x)[:2] for x in locations.values()])
        data["grid_control"] = {k: dict(**control_mask(terrain, pb, v), b_m=b if np.isfinite(b) else None)
                                for (k, v), b in zip(locations.items(), other_grid)}
        residual = height-a
        distance = np.hypot((lat-0.6734398)*np.pi/180*R0, (lon-23.4730729)*np.pi/180*R0)
        data["rr"] = dict(n=len(ties), gap_m=stats(gap), angle_deg=np.median(angle),
                          t_minus_a_m=stats(residual[valid]), nearest_valid_m=distance[valid].min(),
                          lt250m=stats(residual[valid & (distance < 250)]),
                          bbox_lat_lon=[[lat.min(), lon.min()], [lat.max(), lon.max()]],
                          count_positive=int((residual > 0).sum()))
        data["sensitivity"] = {}
        for case, delta in {"u1": [1,0,0,0], "u2": [0,0,1,0], "v1": [0,1,0,0], "v2": [0,0,0,1],
                            "one_base": [1,1,1,1], "opposite": [-1,0,1,0],
                            "opposite2": [-2,0,2,0]}.items():
            _, _, h, g, _ = measure(pb, cams, obs+delta)
            data["sensitivity"][case] = dict(delta_px=delta, median_dh_m=np.median((h-height)[valid]),
                                             median_gap_m=np.median(g[valid]))
        data["sensitivity"]["baseline_gap_m"] = np.median(gap[valid])
        data["angular_pitch_arcsec"] = {p: abs(cams[p].pitch/cams[p].f)*180/np.pi*3600 for p in PIDS}
    with pb.camera_set(local/"orbit", solution="regular") as cams:
        rlat, rlon, rh, rg, _ = measure(pb, cams, obs)
        ra = sample_a(terrain, rlat, rlon)
        both = np.isfinite(ra+a)
        xy = np.column_stack((rlat-lat, (rlon-lon)*np.cos(np.radians(lat))))
        data["orbit_swap"] = dict(n_common=int(both.sum()), regular_gap_m=np.median(rg[both]),
                                  shift_horizontal_m=stats(np.linalg.norm(np.radians(xy[both])*R0, axis=1)),
                                  grail_gap_m=np.median(gap[both]),
                                  regular_minus_grail_h_m=stats((rh-height)[both]),
                                  a_regular_minus_a_grail_m=stats((ra-a)[both]),
                                  regular_minus_a_m=stats((rh-ra)[both]),
                                  grail_minus_a_m=stats(residual[both]))
    data["horizontal_scenarios"] = horizontal(terrain, lat, lon, height, a)
    b = sample_b(local/"a11", zip(lat, lon))
    joint = np.isfinite(a+b)
    data["same_source"] = dict(t_minus_a_m=stats(residual[joint]),
                               t_minus_b_m=stats((height-b)[joint]), b_minus_a_m=stats((b-a)[joint]))
    data["a_minus_lola_m"] = lola_check(centers, terrain, lat[valid], lon[valid])
    return data, detail


def tabulate(detail):
    f = io.StringIO()
    writer = csv.DictWriter(f, list(detail[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(detail)
    return f.getvalue()


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 8)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="project containing 04_月球数据")
    parser.add_argument("--local", type=Path, help="cache directory, defaults to ROOT/local")
    parser.add_argument("--write", action="store_true", help="update both result files in this folder")
    args = parser.parse_args()
    root = args.root.resolve()
    raw, detail = run(root, args.local.resolve() if args.local else root/"local")
    result, table = clean(raw), tabulate(clean(detail))
    if args.write:
        CSV.write_text(table, encoding="utf8", newline="\n")
        BASE.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    if table != CSV.read_text(encoding="utf8"):
        raise ValueError("per-spot checks differ")
    if result != json.loads(BASE.read_text(encoding="utf8")):
        raise ValueError("results differ from archived numbers or input checksums")
    print("PASS: 2011 control point, pair, reference products, masks, perturbations, LOLA plane sweep")
