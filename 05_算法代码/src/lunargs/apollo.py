"""E002: Apollo 11 real NAC image experiment, same-source diagnostic only."""
import csv
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from . import rectify, sweep
from .records import ROOT, digest, read_json, write_result

MODEL = ROOT/"01_基础知识/affine_a11"
DATA = ROOT/"04_月球数据"
SENSOR = DATA/"imagery"
PRODUCT = DATA/"apollo11"
DTM = "NAC_DTM_APOLLO11_E008N0234.IMG"
CONF = "NAC_DTM_APOLLO11_CONF.IMG"


def adapter(folder, name):
    """Load a project data reader only from its expected source directory."""
    sys.path.insert(0, str(folder))
    try:
        mod = import_module(name)
        if Path(mod.__file__).resolve() != folder/(name+".py"):
            raise RuntimeError("conflicting data reader: "+name)
        return mod
    finally:
        sys.path.pop(0)


def read_pair(cfg):
    """No elevation grid is read here."""
    cam = adapter(MODEL, "camera")
    nac = adapter(SENSOR, "nac")
    model = cam.load()
    ids = cfg["pids"]
    if model["anchor"] != cfg["anchor"] or model["pairs"][cfg["year"]] != ids:
        raise ValueError("unexpected pair or origin")
    pair = rectify.Pair.from_cameras(*zip(*(cam.params(p, model) for p in ids)))
    n, gsd = cfg["n"], cfg["gsd_m"]
    limit = cfg["stereo"]["max_abs_m"]
    diag = pair.check(n, gsd, limit)
    choice, ring = cam.choose(int(cfg["year"]), diag["radius_m"], abs_z_m=limit,
                              **cfg["affine_limits"])
    if choice != "affine":
        raise ValueError("patch outside validated affine model")
    diag["validation_radius_m"] = ring
    diag["sources"] = {}
    with (SENSOR/"strips.csv").open(encoding="utf8") as f:
        strips = {row["product"]:row for row in csv.DictReader(f)}
    with (SENSOR/"manifest.csv").open(encoding="utf8") as f:
        labels = {row["product"]:row for row in csv.DictReader(f)}
    images = []
    for i, p in enumerate(ids):
        strip, first = nac.read_strip(p)
        meta = nac.label(nac.DATA/(p+".lbl"))
        if (digest(nac.strip_path(p)) != strips[p]["sha256"]
                or int(strips[p]["first_line"]) != first
                or int(labels[p]["valid_min"]) != int(meta["VALID_MINIMUM"])
                or float(labels[p]["scale_iof"]) != float(meta["SCALING_FACTOR"])):
            raise ValueError("CDR source check failed for "+p)
        patch = pair.ortho_patch(strip, first, i, n, gsd)
        r = cfg["radiometry"]
        data, stats = rectify.radiometry(patch, r["percentiles"], r["range"])
        diag["sources"][p] = dict(**stats, strip_sha256=strips[p]["sha256"])
        images.append(data)
    return pair, np.stack(images), model, diag


def native_cells(cfg, model):
    """Return unit directions, raw heights and quality at native A grid centres."""
    from pyproj import Transformer, CRS
    import rasterio as rio
    from rasterio.windows import Window
    files = {Path(e["path"]).name:e["sha256"] for e in
             read_json(PRODUCT/"manifest.json")["files"]}
    base = ROOT/"local/a11"
    for name in (DTM, CONF):
        if digest(base/name) != files[name]:
            raise ValueError("unexpected data product: "+name)
    r = cfg["radius_m"]
    geo = CRS.from_proj4(f"+proj=longlat +R={r}")
    p = np.asarray(model["origin_m"])
    lon0, lat0 = np.degrees([np.arctan2(p[1],p[0]), np.arcsin(p[2]/np.linalg.norm(p))])
    with rio.open(base/DTM) as dem, rio.open(base/CONF) as q:
        if (dem.transform != q.transform or dem.crs != q.crs or dem.driver != "PDS"
                or q.driver != "PDS" or dem.shape != q.shape or dem.scales != (1.,)
                or dem.offsets != (0.,) or not np.allclose(dem.res, 2., rtol=0, atol=1.e-9)):
            raise ValueError("unexpected A grids")
        tr = Transformer.from_crs(geo, dem.crs, always_xy=True)
        r0, c0 = dem.index(*tr.transform(lon0, lat0))
        extent = int(np.ceil(cfg["n"]*cfg["gsd_m"]/min(dem.res)))+2
        win = Window(c0-extent, r0-extent, 2*extent+1, 2*extent+1)
        y, x = np.mgrid[-extent:extent+1, -extent:extent+1]
        rows, cols = y+r0, x+c0
        xy = dem.transform * (cols+.5, rows+.5)
        ll = Transformer.from_crs(dem.crs, geo, always_xy=True)
        lon, lat = np.deg2rad(ll.transform(*xy)).reshape(2, -1)
        units = np.column_stack((np.cos(lat)*np.cos(lon),
                                 np.cos(lat)*np.sin(lon), np.sin(lat)))
        z = dem.read(1, window=win).astype(float)
        codes = q.read(1, window=win)
        good = np.isin(codes, cfg["quality"]) & np.isfinite(z) & (z > -1.e20)
        good &= (z != dem.nodata) & (dem.read_masks(1,window=win) != 0)
        return units, np.where(good,z,np.nan), rows, cols, codes


def boxmask(shape, margin):
    if margin < 1 or min(shape) <= 2*margin:
        raise ValueError("empty or unguarded evaluation target")
    mask = np.zeros(shape, bool)
    mask[margin:-margin,margin:-margin] = True
    return mask


def clean(z, limit):
    return np.where(np.isfinite(z) & (np.abs(z) <= limit), z, np.nan)


def predict(cfg, pair, ims):
    from .splat import fit_scene
    args = (ims, pair.angles_deg, cfg["gsd_m"])
    splats = fit_scene(*args, **cfg["fit"])
    limit = cfg["stereo"]["max_abs_m"]
    z = {k: clean(np.where(splats["opacity"] >= cfg["opacity_threshold"],
                           splats[k+"_m"], np.nan), limit) for k in ("mean","median","mode")}
    z["sweep"] = sweep.estimate(*args, cfg["stereo"])
    z["zero"] = np.zeros(ims.shape[1:])
    return z, splats


def image_checks(cfg, pair, images, z):
    n, gsd = cfg["n"], cfg["gsd_m"]
    y, x = (np.indices((n, n))-(n-1)/2)*gsd
    target = boxmask(x.shape, cfg["margin_px"])
    common = target.copy()
    projected = {}
    results = {}
    for method, height in z.items():
        xyz = np.stack((x, y, height), axis=-1)
        pair_images = np.stack([rectify.sample(im, pair.uv(xyz,i,n,gsd))
                                for i,im in enumerate(images)])
        projected[method] = pair_images
        ok = np.isfinite(pair_images).all(axis=0) & target
        common &= ok
        results[method] = dict(coverage=float(ok.sum()/target.sum()))
        if method == "sweep":
            bound = cfg["stereo"]["max_abs_m"]
            results[method]["endpoint_fraction"] = (float(np.mean(
                np.abs(height[ok]) >= bound-1.e-8)) if ok.any() else None)
    if common.any():
        for k, imgs in projected.items():
            left, right = imgs[:,common]
            results[k]["mae"] = float(np.mean(np.abs(left-right)))
            results[k]["correlation"] = (float(np.corrcoef(left,right)[0,1])
                                         if min(left.std(),right.std()) > 0 else None)
    return dict(n_target=int(target.sum()), n_common=int(common.sum()), methods=results)


def compare_native(cfg, pair, model, z, cells):
    """Compare native cell elevations and increments, with no post-hoc alignment."""
    rays, ref, r, c, quality = cells
    pred, stats = {}, {}
    mask = None
    for name, h in z.items():
        target, radius = rectify.surface_radius(
            pair, h, rays, model["origin_m"], model["axes"], cfg["gsd_m"],
            cfg["margin_px"], cfg["stereo"]["max_abs_m"])
        mask = target.reshape(ref.shape)
        pred[name] = (radius-cfg["radius_m"]).reshape(ref.shape)
    usable = mask & np.isfinite(ref)
    common = usable & np.logical_and.reduce([np.isfinite(v) for v in pred.values()])
    edges = [(common[:-1] & common[1:]), (common[:, :-1] & common[:, 1:])]
    n = int(common.sum())
    nedge = int(sum(e.sum() for e in edges))
    ok = n >= cfg["min_cells"] and nedge >= cfg["min_edges"]
    for name, h in pred.items():
        stats[name] = dict(n_valid=int((usable & np.isfinite(h)).sum()))
        if not ok:
            continue
        diff = h-ref
        d = diff[common]
        increments = np.concatenate([np.diff(diff,axis=i)[e] for i,e in enumerate(edges)])
        stats[name].update(bias_m=float(d.mean()), mae_m=float(np.mean(np.abs(d))),
                           rmse_m=float(np.sqrt(np.mean(d*d))),
                           increment_mae_m=float(np.mean(np.abs(increments))))
    summary = dict(status="ok" if ok else "insufficient", n_target=int(mask.sum()),
                   n_reference=int(usable.sum()), n_common=n, n_edges=nedge, methods=stats)
    rows = []
    for iy, ix in zip(*np.nonzero(mask)):
        pos = (iy, ix)
        def value(a):
            return float(a[pos]) if np.isfinite(a[pos]) else None
        rows.append(dict(case=f"r{r[pos]}c{c[pos]}", row=int(r[pos]), col=int(c[pos]),
                         quality=int(quality[pos]), common=int(common[pos]),
                         product_a_m=value(ref), **{k+"_m":value(v) for k,v in pred.items()}))
    return summary, rows


def run(cfg, out):
    import pyproj
    import rasterio
    import torch
    pair, images, model, geometry = read_pair(cfg)
    height, splats = predict(cfg, pair, images)
    photometry = image_checks(cfg, pair, images, height)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/"surfaces.npz", images=images, opacity=splats["opacity"], **height)
    # Open the shared-source comparison product only after reconstruction.
    native, rows = compare_native(cfg, pair, model, height, native_cells(cfg, model))
    summary = dict(geometry=geometry, stereo=photometry, native=native,
                   independent=False, product=cfg["reference"])
    deps = ["apollo.py", "rectify.py", "splat.py", "sweep.py", MODEL/"camera.py",
            MODEL/"coefficients.json", MODEL/"validation.json", SENSOR/"fetch_nac.py",
            SENSOR/"nac.py", SENSOR/"strips.csv", SENSOR/"manifest.csv", PRODUCT/"manifest.json"]
    write_result(cfg, rows, summary, out, deps, extra=dict(
        torch=torch.__version__, device="cpu", rasterio=rasterio.__version__,
        pyproj=pyproj.__version__, gdal=rasterio.__gdal_version__))
    return rows, summary
