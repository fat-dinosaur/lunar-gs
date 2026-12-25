"""Check approximate ROI membership from a derived ortho, AFTER all CDR matching."""
import cv2 as cv
import numpy as np
from pyproj import Transformer
import rasterio

from data import A, DATA, DTM, VIEWS, pds, read_csv, require, write_csv
from matches import detect, features, pairs
from terrain import GEO

NAME = A + "_M159284852_60CM.IMG"


def ortho():
    raw, = DATA.glob(NAME+".*.raw")
    item, = [r for r in read_csv("downloads.csv") if r["name"] == raw.name]
    first, count = map(int, raw.name.split(".")[-3:-1])
    xml = pds(NAME)
    with rasterio.open(DATA/(NAME+".header")) as ds, rasterio.open(DATA/DTM) as dtm:
        require(xml.findtext(".//{*}file_name") == NAME and
                xml.findtext(".//{*}data_type") == "UnsignedLSB2" and
                int(xml.findtext(".//{*}Array_2D_Image/{*}offset")) == 21160 and
                int(xml.findtext(".//{*}file_size")) == int(item["source_bytes"])
                == 21160*(1+ds.height), NAME)
        require(ds.width == 10580 and ds.crs == dtm.crs and ds.dtypes == ("uint16",)
                and int(item["first_byte"]) == 21160*(first+1), NAME)
        # Orient north and east as in view 0. Undo both reversals for map coordinates.
        x0, x1 = 704, 5696
        img = np.fromfile(raw, "<u2").reshape(count, ds.width)[::-1, x0:x1][:, ::-1]
        xy, desc = detect(img, (img > 2) & (img < 65534))
        xy[:, 0] = x1-1-xy[:, 0]
        xy[:, 1] = first+count-1-xy[:, 1]
        return (xy, desc), ds.transform, ~dtm.transform, Transformer.from_crs(ds.crs, GEO, always_xy=True)


def locate(region, ties, tracks):
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    cv.setRNGSeed(1206)
    src = features(VIEWS[0], False)
    dst, image, grid, geo = ortho()
    hits, stats = pairs([src, dst], 0, 1, (VIEWS[0], NAME))
    # Join identical full-frame view-0 coordinates, never extrapolate by the affine.
    lookup = {}
    for u, v, _, err in hits:
        key = tuple(round(x, 5) for x in src[0][u])
        lookup.setdefault(key, (dst[0][v], err))

    def localize(role, tid, key):
        if key not in lookup:
            return
        (s, l), err = lookup[key]
        x, y = image * (s+.5, l+.5)
        col, row = grid * (x, y)
        lon, lat = geo.transform(x, y)
        inside = int(0 <= row-region["row0"] < region["side_px"]
                     and 0 <= col-region["col0"] < region["side_px"])
        rows.append(dict(source=role, row_id=tid, sample=key[0], line=key[1],
                         ortho_sample=round(s, 4), ortho_line=round(l, 4),
                         lon_e_deg=round(lon, 7), lat_deg=round(lat, 7),
                         affine_residual_px=round(err, 4), inside_roi=inside))

    rows = []
    for idx, r in enumerate(ties, 1):
        if r["view1"] == VIEWS[0]:
            localize("primary", idx, (r["sample1"], r["line1"]))
    for r in tracks:
        localize("joint", r["track_id"], (r[VIEWS[0]+"_sample"], r[VIEWS[0]+"_line"]))
    write_csv("ortho_check.csv", rows)
    return dict(cdr=VIEWS[0], ortho=NAME, mutual=stats["mutual"], affine_kept=len(hits),
                **{role: dict(placed=sum(r["source"] == role for r in rows),
                              inside=sum(r["inside_roi"] for r in rows if r["source"] == role))
                   for role in ("primary", "joint")})
