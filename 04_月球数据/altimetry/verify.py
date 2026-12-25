"""通过 NumPy 定长记录和 GDAL 栅格定位独立复核结果。先运行 lola.py。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from scipy.ndimage import map_coordinates

from lola import HERE, CACHE, DTM, CONF, digest


def check(images):
    root = CACHE / "results"
    points = np.genfromtxt(root / "points.csv", delimiter=",", names=True, encoding="ascii",
                           dtype=None, converters={"dtm_m": float, "dtm_minus_lola_m": float})
    # 按 32 位字读取，跳过头 10 字和尾 4 字，再将 5 个光斑各拆成 10 字。
    n = 0
    with (HERE / "manifest.csv").open() as inp:
        for item in csv.DictReader(inp):
            words = np.fromfile(CACHE / (Path(item["stem"]).name + ".dat"), "<i4").reshape(-1, 64)
            slots = words[:, 10:60].reshape(-1, 5, 10)
            lon, lat, radius, rng, flag = (slots[:, :, j] for j in (0, 1, 2, 3, 9))
            ok = ((lon >= 233700000) & (lon <= 235100000) & (lat >= 3100000) & (lat <= 12400000)
                  & ((flag & 0x4ff) == 0) & (radius > 0) & (rng != -1) & (rng != 0)
                  & ((words[:, 60, None] & 65535) != 65535) & (words[:, 0, None] != -1))
            row, spot = np.nonzero(ok)
            p = points[points["orbit"] == int(item["orbit"])]
            np.testing.assert_array_equal(p["record"], row + int(item["first_record"]))
            np.testing.assert_array_equal(p["spot"], spot+1)
            np.testing.assert_array_equal(p["radius_mm"], radius[ok])
            np.testing.assert_array_equal(p["lon_e"], lon[ok]/1e7)
            np.testing.assert_array_equal(p["lat_n"], lat[ok]/1e7)
            np.testing.assert_allclose(p["h_m"], radius[ok]/1000 - 1737400, atol=1e-8, rtol=0)
            n += len(row)
    if n != len(points):
        raise ValueError("Unexpected orbit")
    with rasterio.open(images / DTM) as z, rasterio.open(images / CONF) as q:
        if z.transform != q.transform or z.shape != q.shape or z.crs != q.crs:
            raise ValueError("Different grids")
        to_grid = Transformer.from_crs("+proj=longlat +R=1737400", z.crs, always_xy=True)
        xx, yy = to_grid.transform(points["lon_e"], points["lat_n"])
        c, r = ~z.transform * (xx, yy)
        c, r = c - .5, r - .5
        np.testing.assert_allclose(c, points["col0"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(r, points["row0"], atol=1e-6, rtol=0)
        terrain, conf = z.read(1), q.read(1)
        mask = np.isin(conf, [10, 11, 12, 13, 14]) & (terrain != z.nodata) & np.isfinite(terrain)
        rows, cols = np.floor(r).astype(int), np.floor(c).astype(int)
        good = (rows >= 0) & (rows < z.height-1) & (cols >= 0) & (cols < z.width-1)
        good[good] &= np.logical_and.reduce([mask[rows[good]+u, cols[good]+v]
                                             for u in (0, 1) for v in (0, 1)])
        np.testing.assert_array_equal(good, points["status"] == "ok")
        vals = map_coordinates(terrain, [r[good], c[good]], order=1, output=np.float64)
        np.testing.assert_allclose(vals, points["dtm_m"][good], atol=1e-6, rtol=0)
        error = vals - points["h_m"][good]
        np.testing.assert_allclose(error, points["dtm_minus_lola_m"][good], atol=1e-6, rtol=0)
    for name in ("metrics.csv", "windows.csv", "examples.csv"):
        if (root / name).read_bytes() != (HERE / name).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Changed reference " + name)
    print(f"{n} valid, {len(error)} compared, RMSE {np.sqrt(np.mean(error**2)):.6f} m")
    print("points.csv SHA-256", digest(root / "points.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=CACHE)
    check(parser.parse_args().images)
