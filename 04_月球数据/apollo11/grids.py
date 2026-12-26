"""Native raster checks and strict interpolation on a 4 m Apollo 11 grid."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import CRS, Transformer
import rasterio as rio
from scipy.ndimage import map_coordinates

from fetch import CACHE

IDS = dict(A="NAC_DTM_APOLLO11", B="NAC_IFPASP_00775N023427_1",
           C="NAC_IFPASP_00674N023417_1")
GEO = CRS.from_proj4("+proj=longlat +R=1737400")
EQC = CRS.from_proj4("+proj=eqc +lon_0=180 +lat_ts=1 +R=1737400")
TO_LL = Transformer.from_crs(EQC, GEO, always_xy=True)
TO_XY = Transformer.from_crs(GEO, EQC, always_xy=True)
LEFT, TOP = -4748754, 37496
DX, H, W = 4, 6989, 1055
LM = (23.47314, 0.67416)  # LROC Featured Sites, not a control point


def xml_fields(ds):
    root = ET.parse(Path(ds.name).with_suffix(".xml"))
    fields = ("logical_identifier", "version_id", "product_version_id", "creation_date_time",
              "start_date_time", "stop_date_time", "data_type", "map_projection_name",
              "latitude_type", "longitude_direction", "a_axis_radius")
    info = {key: root.findtext(".//{*}" + key) for key in fields}
    if ds.driver == "PDS":
        # A: the detached CONF XML offset differs from the IMG's PDS3 pointer.
        info["xml_offset_bytes"] = int(root.findtext(".//{*}Array_2D_Image/{*}offset"))
        path = Path(ds.name)
        with path.open("rb") as f:
            head = f.read(1024).decode("ascii")
        size = int(re.search(r"RECORD_BYTES\s*=\s*(\d+)", head)[1])
        rec = int(re.search(r"\^IMAGE\s*=\s*(\d+)", head)[1])
        offset = (rec-1)*size
        info["attached_offset_bytes"] = offset
        if offset+ds.height*size != path.stat().st_size:
            raise ValueError("Unexpected PDS3 record count")
        direct = np.memmap(path, mode="r", offset=offset, shape=ds.shape,
                           dtype=np.dtype(ds.dtypes[0]).newbyteorder("<"))
        if not np.array_equal(direct, ds.read(1)):
            raise ValueError("PDS3/GDAL mismatch")
    return info


def metadata(ds):
    crs = CRS.from_user_input(ds.crs)
    if (crs.ellipsoid.semi_major_metre != 1737400 or crs.ellipsoid.semi_minor_metre != 1737400
            or ds.transform.b or ds.transform.d or ds.transform.e != -ds.transform.a):
        raise ValueError(f"Unexpected geometry: {ds.name}")
    to_ll = Transformer.from_crs(crs, GEO, always_xy=True)
    x, y = zip(*[(x, y) for x in ds.bounds[::2] for y in ds.bounds[1::2]])
    lon, lat = to_ll.transform(x, y)
    return dict(file=Path(ds.name).name, pds4=xml_fields(ds), crs_wkt=ds.crs.to_wkt(),
                width=ds.width, height=ds.height, bands=ds.count, dtype=ds.dtypes[0],
                nodata=ds.nodata, scale=ds.scales[0], offset=ds.offsets[0],
                corner_affine=list(ds.transform)[:6], area_or_point=ds.tags().get("AREA_OR_POINT"),
                corner_bbox_lon_lat_deg=[min(lon), min(lat), max(lon), max(lat)])


def quality(ds, key):
    if key == "A":
        q = ds.read(1)
        freq = np.bincount(q.ravel())
        return (q >= 10) & (q <= 14), {str(i): int(freq[i]) for i in np.nonzero(freq)[0]}
    # These two IFPASP maps are RGB, not confidence scores. Reject unknown colors.
    rgb = ds.read()
    counts = {}
    for name, color in [("black", (0, 0, 0)), ("red", (255, 0, 0)), ("gray", (200, 200, 200))]:
        hits = (rgb[0] == color[0]) & (rgb[1] == color[1]) & (rgb[2] == color[2])
        counts[name] = int(hits.sum())
        if name == "gray":
            good = hits
    if sum(counts.values()) != good.size:
        raise ValueError(f"Unknown GOODPIXEL colors in {key}")
    return good, counts


def nearest_index(length, origin, step, q_origin, q_step):
    # Containing quality cell at a DEM pixel center (nearest, ties to right/bottom).
    return np.floor((origin - q_origin + (np.arange(length) + .5) * step) / q_step).astype(int)


def project_quality(dem, mask, good):
    if dem.crs != mask.crs:
        raise ValueError("Expected same CRS within one product")
    t, q = dem.transform, mask.transform
    cols = nearest_index(dem.width, t.c, t.a, q.c, q.a)
    rows = nearest_index(dem.height, t.f, t.e, q.f, q.e)
    sampled = good[np.ix_(rows.clip(0, mask.height-1), cols.clip(0, mask.width-1))]
    sampled[(rows < 0) | (rows >= mask.height), :] = False
    sampled[:, (cols < 0) | (cols >= mask.width)] = False
    return sampled


def native(dem, mask, key):
    meta = dict(dem=metadata(dem), quality=metadata(mask))
    readme = (CACHE / (IDS[key] + "_README.TXT")).read_text(encoding="utf-8", errors="replace")
    meta["observations_LR"] = re.findall(r"(M[0-9]+) L/R", readme)
    if len(meta["observations_LR"]) != 2 or (key == "A" and dem.transform != mask.transform):
        raise ValueError("Unexpected source images or confidence grid")
    if (dem.count, dem.scales, dem.offsets) != (1, (1.0,), (0.0,)):
        raise ValueError("Unexpected DEM encoding")
    good, counts = quality(mask, key)
    meta["quality"]["counts"] = counts
    accepted = project_quality(dem, mask, good)
    z = dem.read(1)
    valid = np.isfinite(z) & (z != dem.nodata) & (z > -1e20)
    clean = valid & accepted
    if not np.array_equal(valid, dem.read_masks(1) != 0):
        raise ValueError("Check special pixels against GDAL masks")
    meta["dem"].update(valid=int(valid.sum()), accepted=int(clean.sum()),
                       accepted_but_invalid=int(accepted.sum() - clean.sum()),
                       min_m=float(np.min(z[valid])), max_m=float(np.max(z[valid])))
    return z, valid, clean, meta


def four_valid(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def common_grid(dem, z, valid, clean):
    # Always test the four contributing DEM centers, before interpolating heights.
    ok, use = four_valid(valid), four_valid(clean)
    if z.shape == (2*H, 2*W+1):
        if not (CRS(dem.crs).equals(EQC, ignore_axis_order=True)
                and np.allclose(list(dem.transform)[:6], [2, 0, LEFT, 0, -2, TOP], atol=1e-4, rtol=0)):
            raise ValueError("Anchor grid mismatch")
        # A: all weights 1/4. Drop its unmatched last column.
        z[~valid] = 0
        h = z[:, :-1].reshape(H, 2, W, 2).mean(axis=(1, 3), dtype=np.float64)
        h[~ok[::2, ::2]] = np.nan
        return h, use[::2, ::2].copy()

    tr = Transformer.from_crs(EQC, dem.crs, always_xy=True)
    t = dem.transform
    x = LEFT + (np.arange(W) + .5) * DX
    h = np.full((H, W), np.nan)
    qa = np.zeros((H, W), dtype=bool)
    for i in range(0, H, 256):
        s = slice(i, min(i+256, H))
        y = TOP - (np.arange(s.start, s.stop) + .5) * DX
        east, north = tr.transform(*np.meshgrid(x, y), errcheck=True)
        u, v = (east - t.c) / t.a - .5, (north - t.f) / t.e - .5
        c, r = np.floor(u).astype(int), np.floor(v).astype(int)
        inside = (c >= 0) & (c < ok.shape[1]) & (r >= 0) & (r < ok.shape[0])
        c, r = c.clip(0, ok.shape[1]-1), r.clip(0, ok.shape[0]-1)
        support = inside & ok[r, c]
        qa[s] = inside & use[r, c]
        h[s][support] = map_coordinates(z, [v[support], u[support]], order=1, output=np.float64)
    return h, qa


def read_all():
    heights, strict, meta = {}, {}, {}
    for key, name in IDS.items():
        image, mask = ("_E008N0234.IMG", "_CONF.IMG") if key == "A" else ("_DEM.TIF", "_GOODPIXEL.TIF")
        with rio.open(CACHE / (name + image)) as d, rio.open(CACHE / (name + mask)) as q:
            z, valid, good, meta[key] = native(d, q, key)
            heights[key], strict[key] = common_grid(d, z, valid, good)
            del z, valid, good
        print(key, meta[key]["dem"]["valid"], meta[key]["quality"]["counts"], flush=True)
    return heights, strict, meta
