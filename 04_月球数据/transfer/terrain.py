"""Test the 1024 m terrain window. No image-to-ground registration is inferred."""
import numpy as np
from pyproj import Transformer
import rasterio as rio
from scipy.ndimage import map_coordinates
import tifffile

from data import DATA, A, B, C, DTM, CONF, pds, read_csv, require

LAT, LON = 36.205, 102.510
R = 1737400
GEO = f"+proj=longlat +R={R}"
N = 512


def summary(a):
    return dict(zip(("p05", "median", "p95"), np.percentile(a, [5, 50, 95]).round(4).tolist()))


def window_tif(name):
    """Only uncompressed, contiguous one-row strips from the two selected TIFFs."""
    raw, = DATA.glob(name+".*.raw")
    first, count = map(int, raw.name.split(".")[-3:-1])
    item, = [r for r in read_csv("downloads.csv") if r["name"] == raw.name]
    header = DATA/(name+".header")
    xml = pds(name)
    with rio.open(header) as ds, tifffile.TiffFile(header) as tif:
        page = tif.pages[0]
        require(xml.findtext(".//{*}file_name") == name and
                int(xml.findtext(".//{*}file_size")) == int(item["source_bytes"]), name)
        require(page.compression == 1 and page.rowsperstrip == 1 and page.planarconfig == 1
                and tif.byteorder == "<", "Unsupported TIFF storage")
        shape = (count, ds.width) if ds.count == 1 else (count, ds.width, 3)
        step = ds.width*ds.count*page.dtype.itemsize
        require(page.dataoffsets[first] == int(item["first_byte"]) and all(
            page.databytecounts[r] == step and page.dataoffsets[r] == page.dataoffsets[first]+(r-first)*step
            for r in range(first, first+count)), name)
        a = np.fromfile(raw, dtype=page.dtype).reshape(shape)
        if ds.count == 1:
            require(ds.dtypes == ("int16",) and ds.nodata == -32767 and
                    ds.scales == (1.,) and ds.offsets == (0.,), name)
        else:
            require(ds.count == 3 and ds.dtypes[0] == "uint8", name)
        return a, ds.transform * rio.Affine.translation(0, first), ds.crs


def asp(product, crs, x, y):
    z, t, frame = window_tif(product+"_DEM.TIF")
    rgb, q, qframe = window_tif(product+"_GOODPIXEL.TIF")
    require(qframe == frame, product)
    good = np.all(rgb == 200, axis=2)
    red = np.all(rgb == [255, 0, 0], axis=2)
    black = np.all(rgb == 0, axis=2)
    require((good | red | black).all(), "Unknown GOODPIXEL color")
    # Project the comparison centers to this DEM. Check each of four source
    # neighbors at its own ground position in the differently sampled RGB map.
    u, v = Transformer.from_crs(crs, frame, always_xy=True).transform(x, y, errcheck=True)
    c, r = (~t) * (u, v)
    c, r = c-.5, r-.5
    numeric = np.ones(c.shape, bool)
    accepted = np.ones(c.shape, bool)
    for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
        i, j = np.floor(r).astype(int)+di, np.floor(c).astype(int)+dj
        require(0 <= i.min() and i.max() < len(z) and 0 <= j.min() and j.max() < z.shape[1], product)
        numeric &= z[i, j] != -32767
        s, l = (~q) * (t * (j+.5, i+.5))
        k, m = np.floor(l).astype(int), np.floor(s).astype(int)
        require(0 <= k.min() and k.max() < len(rgb) and 0 <= m.min() and m.max() < rgb.shape[1], product)
        accepted &= good[k, m]
    h = map_coordinates(z, [r, c], order=1, output=np.float64)
    return h, numeric & accepted, dict(id=product, numeric=int(numeric.sum()), step_m=t.a,
        goodpixel_step_m=q.a, quality_strip_rgb_counts=dict(gray=int(good.sum()),
        black=int(black.sum()), red=int(red.sum())), source_crs=frame.to_wkt())


def check_frame(ds, name):
    """Check grid placement against geographic bounds rather than trust XML corner X."""
    xml = pds(name)
    for axis in "abc":
        require(float(xml.findtext(".//{*}"+axis+"_axis_radius"))*1000 == R, name)
    require(xml.findtext(".//{*}latitude_type") == "Planetocentric" and
            xml.findtext(".//{*}longitude_direction") == "Positive East", name)
    published = [float(xml.findtext(".//{*}"+k+"_bounding_coordinate"))
                 for k in ("west", "south", "east", "north")]
    xy = Transformer.from_crs(ds.crs, GEO, always_xy=True).transform_bounds(*ds.bounds)
    require(np.max(np.abs(np.subtract(xy, published))) < .0002, name+" bounds")
    report = dict(outer_wsen_deg=xy, published_wsen_deg=published)
    if name.startswith(A):
        corner = [float(xml.findtext(".//{*}upperleft_corner_"+k)) for k in "xy"]
        x, y = ds.xy(0, 0)
        require(x < 0 and np.allclose([-x, y], corner, atol=1e-5, rtol=0), name+" corner")
        report.update(xml_upperleft_m=corner, img_first_center_m=[x, y])
    return report


def terrain():
    frames = {}
    for name in (DTM, CONF, B+"_DEM.TIF", C+"_DEM.TIF", A+"_M159284852_60CM.IMG"):
        with rio.open(DATA/(name if name in (DTM, CONF) else name+".header")) as ds:
            frames[name] = check_frame(ds, name)
    with rio.open(DATA/DTM) as d, rio.open(DATA/CONF) as q:
        require(d.crs == q.crs and d.transform == q.transform and d.shape == q.shape and
                d.dtypes == ("float32",) and q.dtypes == ("uint8",), "Primary DTM")
        for ds, name in [(d, DTM), (q, CONF)]:
            offset = (DATA/name).stat().st_size-ds.width*ds.height*np.dtype(ds.dtypes[0]).itemsize
            direct = np.memmap(DATA/name, mode="r", offset=offset, shape=ds.shape, dtype=ds.dtypes[0])
            require(np.array_equal(ds.read(1), direct), "Incorrect PDS3 label offset")
        to_geo = Transformer.from_crs(d.crs, GEO, always_xy=True)
        row, col = d.index(*Transformer.from_crs(GEO, d.crs, always_xy=True).transform(LON, LAT))
        i, j = row-N//2, col-N//2
        left, top = d.transform * (j, i)
        right, bottom = d.transform * (j+N, i+N)
        bounds = [*to_geo.transform(left, bottom), *to_geo.transform(right, top)]
        z, conf = d.read(1), q.read(1)
        numeric = np.isfinite(z) & (z > -1e20) & (z != d.nodata)
        good = numeric & (conf >= 10) & (conf <= 14)
        win = np.s_[i:i+N, j:j+N]
        a = z[win].astype(float)
        ok = good[win]
        freq = np.bincount(conf[win].ravel())
        meta = dict(id=A, width=d.width, height=d.height, step_m=d.transform.a,
                    full_numeric=int(numeric.sum()), full_accepted=int(good.sum()),
                    numeric=int(numeric[win].sum()), source_crs=d.crs.to_wkt(),
                    conf_window_counts={str(n): int(freq[n]) for n in np.flatnonzero(freq)})
        dr, dc = np.indices(a.shape)
        x, y = d.transform * (j+dc+.5, i+dr+.5)
        b, qb, mb = asp(B, d.crs, x, y)
        c, qc, mc = asp(C, d.crs, x, y)
    common = ok & qb & qc
    require(common.mean() > .5, "Insufficient support")
    for arr, mask, item in [(a, ok, meta), (b, qb, mb), (c, qc, mc)]:
        item.update(accepted=int(mask.sum()), elevation_m=summary(arr[mask]))
    delta = {}
    for pair, values in [("B-A", b-a), ("C-A", c-a), ("C-B", c-b)]:
        v = values[common]
        delta[pair] = dict(**summary(v), rmse=round(float(np.mean(v*v)**.5), 4),
                           nmad=round(float(1.4826*np.median(np.abs(v-np.median(v)))), 4))
    return dict(row0=i, col0=j, side_px=N, bbox_wsen_deg=bounds, width_m=2*N, common=int(common.sum()),
                fraction=float(common.mean()), projected_area_m2=int(common.sum())*4,
                A=meta, B=mb, C=mc, frames=frames, nominal_grid_difference_m=delta)


if __name__ == "__main__":
    print(terrain())
