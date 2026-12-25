"""Independent spot checks of the local export, plus synthetic tests of the estimators."""
import csv

import numpy as np
import rasterio as rio
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, shift

from audit import HERE, PAIRS, windows
from fetch import CACHE, verify
from grids import DX, EQC, H, IDS, LEFT, TOP, W
from stability import PAD, SIDE, alignment, block_means


def synthetic():
    # Translation, sign convention, vertical correction, no use of test heights in fit.
    rng = np.random.default_rng(3)
    n = SIDE + 2*PAD
    a = gaussian_filter(rng.normal(size=(n, n)), 1.2)*4
    b = shift(a, (2.4, -1.6), mode="reflect") + 7
    q = {k: np.ones_like(a, dtype=bool) for k in "AB"}
    z = dict(A=a, B=b)
    first = alignment(z, q, "AB", PAD, PAD)
    assert abs(first["sample_east_m"] + 1.6*DX) < .25
    assert abs(first["sample_north_m"] + 2.4*DX) < .25
    assert abs(first["subtract_m"] - 7) < .02
    b[PAD:-PAD, PAD:-PAD] += 20
    second = alignment(z, q, "AB", PAD, PAD)
    for k in ["sample_east_m", "sample_north_m", "subtract_m"]:
        assert first[k] == second[k]
    assert abs(second["xyz_median_m"] - 20) < .03
    const = np.full((SIDE, SIDE), 7.)
    const[:32] = np.nan
    assert set(block_means(const, 32, rng).values()) == {7.}


def spot_checks():
    # Independently recompute bilinear weights and mask lookups, including invalid cells.
    rng = np.random.default_rng(11)
    rows, cols = rng.integers(H, size=2000), rng.integers(W, size=2000)
    x, y = rio.transform.xy(rio.Affine(DX, 0, LEFT, 0, -DX, TOP), rows, cols)
    with rio.open(CACHE / "comparison_4m.tif") as stack:
        assert stack.shape == (H, W) and stack.descriptions == tuple(IDS.values())
        for band, (key, name) in enumerate(IDS.items(), 1):
            suffix, mask = ("_E008N0234.IMG", "_CONF.IMG") if key == "A" else ("_DEM.TIF", "_GOODPIXEL.TIF")
            actual = stack.read(band)[rows, cols]
            expected = np.full(actual.shape, np.nan)
            with rio.open(CACHE / (name+suffix)) as d, rio.open(CACHE / (name+mask)) as q:
                x1, y1 = Transformer.from_crs(EQC, d.crs, always_xy=True).transform(x, y)
                z, quality = d.read(1), q.read()
                for i, (e, n) in enumerate(zip(x1, y1)):
                    c, r = (~d.transform) * (e, n)
                    col, row = int(np.floor(c-.5)), int(np.floor(r-.5))
                    if not (0 <= col < d.width-1 and 0 <= row < d.height-1):
                        continue
                    value = 0.
                    for a, b in [(row, col), (row, col+1), (row+1, col), (row+1, col+1)]:
                        u, v = d.transform * (b+.5, a+.5)
                        j, k = np.floor((~q.transform) * (u, v)).astype(int)
                        if not (0 <= k < q.height and 0 <= j < q.width) or z[a, b] == d.nodata:
                            break
                        pixel = quality[:, k, j]
                        if not (10 <= pixel[0] <= 14 if key == "A" else np.all(pixel == 200)):
                            break
                        value += float(z[a, b]) * (1-abs(c-b-.5)) * (1-abs(r-a-.5))
                    else:
                        expected[i] = value
            np.testing.assert_allclose(actual, expected, rtol=0, atol=.0002, equal_nan=True)
            print(key, "valid / checked", int(np.isfinite(actual).sum()), len(actual))
        with (HERE / "results/differences.csv").open(encoding="utf-8") as f:
            data = {(d["region"], d["diff"]): d for d in csv.DictReader(f) if d["mode"] == "quality"}
        for name, r, c in windows():
            h = stack.read(window=((r, r+SIDE), (c, c+SIDE))).astype(float)
            use = np.isfinite(h).all(axis=0)
            for a, b in PAIRS:
                delta = (h["ABC".index(b)]-h["ABC".index(a)])[use]
                row = data[name, b+"-"+a]
                assert int(row["n"]) == len(delta)
                assert abs(float(row["rmse_m"])-np.sqrt(np.mean(delta**2))) < .0003


if __name__ == "__main__":
    verify()
    synthetic()
    spot_checks()
    print("Checks passed.")
