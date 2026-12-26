"""Recompute the Apollo 11 comparison from verified local files (no network)."""
import argparse
import csv
import json
import sys

import numpy as np
import pyproj
import rasterio as rio
import scipy

from fetch import CACHE, HERE, LIMIT, verify
from grids import DX, EQC, H, IDS, LEFT, LM, TO_LL, TO_XY, TOP, W, read_all
from profile_plot import chart, strips
from stability import PAD, SIDE, alignment, block_means

PAIRS = ("AB", "AC", "BC")  # right minus left
CENTERS = {"North": (23.44, 1.0), "LM": LM, "South": (23.44, .47)}
GEOTRANSFORM = rio.Affine(DX, 0, LEFT, 0, -DX, TOP)


def csv_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 8) if isinstance(v, (np.floating, float)) else v
                             for k, v in row.items()})


def windows():
    for name, (lon, lat) in CENTERS.items():
        x, y = TO_XY.transform(lon, lat)
        r = round((TOP-y)/DX)-SIDE//2
        c = round((x-LEFT)/DX)-SIDE//2
        if min(r, c, H-r-SIDE, W-c-SIDE) < PAD:
            raise ValueError("Incomplete control ring")
        yield name, r, c


def bbox(r, c, height, width):
    left, top = GEOTRANSFORM * (c, r)
    right, bottom = GEOTRANSFORM * (c+width, r+height)
    west, south = TO_LL.transform(left, bottom)
    east, north = TO_LL.transform(right, top)
    return dict(west_deg=west, south_deg=south, east_deg=east, north_deg=north)


def coverage(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    bounds = bbox(int(rows[0]), int(cols[0]), int(np.ptp(rows))+1, int(np.ptp(cols))+1)
    count = int(mask.sum())
    return dict(cells=count, fraction=count/(W*H), projected_km2=count*DX**2/1e6, **bounds)


def stats(d):
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Empty sample or invalid height difference")
    q05, med, q95 = np.percentile(d, [5, 50, 95])
    return dict(n=int(d.size), mean_m=d.mean(), median_m=med, rmse_m=np.sqrt(np.mean(d*d)),
                mae_m=np.mean(np.abs(d)), nmad_m=1.4826*np.median(np.abs(d-med)),
                p05_m=q05, p95_m=q95, p95_abs_m=np.percentile(np.abs(d), 95))


def export_grids(z, qa):
    used = sum(p.stat().st_size for p in CACHE.parent.rglob("*") if p.is_file())
    if used + 100_000_000 > LIMIT:
        raise OSError("Insufficient cache budget")
    path = CACHE / "comparison_4m.tif"
    with rio.open(path, "w", driver="GTiff", crs=EQC.to_wkt(), transform=GEOTRANSFORM,
                  height=H, width=W, count=3, dtype="float32", tiled=True, compress="deflate",
                  nodata=np.nan) as out:
        for i, key in enumerate(IDS, 1):
            out.write(np.where(qa[key], z[key], np.nan).astype("float32"), i)
            out.set_band_description(i, IDS[key])
            out.set_band_unit(i, "m")
    with rio.open(path) as check:
        for i, key in enumerate(IDS, 1):
            h = check.read(i)
            assert np.array_equal(np.isfinite(h), qa[key])
            assert np.max(np.abs(h[qa[key]]-z[key][qa[key]])) < .0002


def run(export=False):
    verify()
    z, qa, meta = read_all()
    if not (meta["A"]["observations_LR"] == meta["B"]["observations_LR"]
            and set(meta["A"]["observations_LR"]).isdisjoint(meta["C"]["observations_LR"])):
        raise ValueError("Unexpected dependency between products")
    numeric = {k: np.isfinite(v) for k, v in z.items()}
    counts, results, regions, uncertainty, offsets, halves = [], [], [], [], [], []
    rng = np.random.default_rng(20261226)
    for mode, masks in [("numeric", numeric), ("quality", qa)]:
        for keys in (*IDS, *PAIRS, "ABC"):
            mask = np.logical_and.reduce([masks[k] for k in keys])
            counts.append(dict(mode=mode, products=keys, **coverage(mask)))
        common = masks["A"] & masks["B"] & masks["C"]
        for pair in PAIRS:
            a, b = pair
            d = z[b] - z[a]
            results.append(dict(region="pair_only", mode=mode, diff=b+"-"+a,
                                **stats(d[masks[a] & masks[b]])))
            results.append(dict(region="ABC", mode=mode, diff=b+"-"+a, **stats(d[common])))
        for name, row, col in windows():
            win = np.s_[row:row+SIDE, col:col+SIDE]
            m = common[win]
            regions.append(dict(region=name, mode=mode, row0=row, col0=col, side_cells=SIDE,
                                cells=int(m.sum()), fraction=m.mean(), **bbox(row, col, SIDE, SIDE)))
            for pair in PAIRS:
                a, b = pair
                delta = z[b][win] - z[a][win]
                label = dict(region=name, mode=mode, diff=b+"-"+a)
                results.append(dict(**label, **stats(delta[m])))
                if mode == "quality":
                    diff = np.where(m, delta, np.nan)
                    uncertainty.append(dict(**label, **block_means(diff, 32, rng),
                                            **block_means(diff, 64, rng)))
                    offsets.append(dict(**label, **alignment(z, qa, pair, row, col)))
                    if name == "LM":
                        for sector in ("west", "east"):
                            halves.append(dict(**label, control=sector,
                                               **alignment(z, qa, pair, row, col, sector)))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    audit = dict(runtime=dict(python=sys.version.split()[0], numpy=np.__version__,
                              rasterio=rio.__version__, gdal=rio.__gdal_version__,
                              pyproj=pyproj.__version__, proj=pyproj.proj_version_str,
                              scipy=scipy.__version__),
                 products=meta, comparison_grid=dict(width=W, height=H,
                 corner_affine=list(GEOTRANSFORM)[:6], crs_wkt=EQC.to_wkt(),
                 full_extent=bbox(0, 0, H, W)))
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8", newline="\n")
    for filename, rows in [("coverage", counts), ("regions", regions), ("differences", results),
                           ("block_intervals", uncertainty), ("alignment", offsets),
                           ("lm_halves", halves)]:
        csv_table(out / (filename+".csv"), rows)
    rows = list(strips(z, qa["A"] & qa["B"] & qa["C"]))
    csv_table(out / "strips.csv", rows)
    chart(out / "strips.svg", rows)
    if export:
        export_grids(z, qa)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="cache a masked GeoTIFF in local/a11")
    run(parser.parse_args().export)
