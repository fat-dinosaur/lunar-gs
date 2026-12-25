"""E004. Score frozen, image-only estimates at native product-A grid centres.

The image and product supports are independent. The former depends on
predicted visibility; it must never prune the latter.
"""
from pathlib import Path

import numpy as np

from . import apollo, fieldstudy, rectify, visibility
from .records import config, write_result

LAYERS = ("sampleable", "visible", "supported")
VIEWS = ("native", "clip", "ortho", "true", "true_clip")
HEIGHT = ("bias_m", "mae_m", "rmse_m", "increment_mae_m")
COUNT = ("n_target", "n_reference", "n_common", "n_edges", "n_valid",
         "n_pixels", "n_valid_z", "n_endpoint", "n_reverse0", "n_reverse1")
PHOTO = tuple(f"{k}_{v}_{a}" for k in LAYERS for v in VIEWS for a in ("mae", "r"))
METRICS = HEIGHT + tuple("n_"+k for k in LAYERS) + PHOTO


def project(cfg, pair, images, raw, z, *, flip=False):
    """Both samplings use the same continuous coordinate and intensity scale.

    A row reversal acts *before* mapping to the original CDR. The 'true'
    column also samples the same surface without reversing rows. It says
    nothing about the true height.
    """
    n, pitch = cfg["n"], cfg["gsd_m"]
    limits = config("E002")["radiometry"]["range"]
    y, x = (np.indices((n, n)) - (n-1)/2)*pitch
    xyz = np.stack([x,y,z], axis=-1)
    native, ortho, actual = [], [], []
    for i, (data, corner, stats) in enumerate(raw):
        lo, hi = stats["low_iof"], stats["high_iof"]
        if not np.isfinite(lo+hi) or not hi > lo:
            raise ValueError("invalid normalization")
        def sample(uv):
            sl = pair.native(uv, i, n, pitch)
            val = rectify.sample(data, sl-corner)
            return (val-lo)/(hi-lo)*(limits[1]-limits[0])+limits[0]
        uv = pair.uv(xyz, i, n, pitch)
        actual.append(sample(uv))
        if flip and i == 1:
            uv[...,1] = n-1-uv[...,1]
            native.append(sample(uv))
        else:
            native.append(actual[-1])
        ortho.append(rectify.sample(images[i],uv))
    native, actual = np.stack(native), np.stack(actual)
    values = dict(native=native, clip=np.clip(native,0,1), ortho=np.stack(ortho),
                  true=actual, true_clip=np.clip(actual,0,1))
    vis = visibility.stereo_visibility(z,pair.angles_deg,pitch,margin_px=cfg["margin_px"],
                                       z_max_m=cfg["stereo"]["max_abs_m"])
    # For bilinear samples four finite neighbours are compulsory, including
    # the right neighbour at integer coordinates (per rectify.sample).
    valid = np.logical_and.reduce([np.isfinite(q).all(axis=0) for q in values.values()])
    return vis, values, valid


def brightness(values, mask, minimum):
    if int(mask.sum()) < minimum:
        return None, None
    left, right = values[:,mask]
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("invalid pixels on the reported support")
    a, b = left-left.mean(), right-right.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    corr = (float(np.clip(a@b/denom,-1.,1.)) if denom > 0 and
            np.ptp(left) > 0 and np.ptp(right) > 0 else None)
    return float(np.mean(abs(left-right))), corr


def comparisons(cfg):
    for m in cfg["methods"]:
        yield "own", (m,)
    for a,b in cfg["pairs"]:
        yield a+"_to_"+b, (a,b)


def blank(site, comp, method, seal):
    return dict(case=f"{site}__{comp}__{method}", site=site, comparison=comp,
                method=method, status=seal["status"], image_digest=seal.get("images"),
                model_digest=seal.get("hashes",{}).get(method), signature=seal.get("signature"),
                **{k:None for k in (*COUNT,*METRICS)})


def evaluate(cfg, site, seal, inputs):
    if inputs is None:
        if seal["status"] == "ok":
            raise ValueError("missing inputs for accepted site")
        return [blank(site, comp, name, seal) for comp, methods in comparisons(cfg)
                for name in methods]
    pair, images, model, raw, heights = inputs
    cells = apollo.native_cells(cfg, model)
    projections = {name:project(cfg,pair,images,raw,z,flip=name=="wrong_rows")
                   for name,z in heights.items()}
    rows = []
    for comp, methods in comparisons(cfg):
        subset = {m:heights[m] for m in methods}
        stats, _ = apollo.compare_native(cfg,pair,model,subset,cells)
        vis = visibility.common_support([projections[m][0] for m in methods])
        valid = np.logical_and.reduce([projections[m][2] for m in methods])
        for m in methods:
            row = blank(site,comp,m,seal)
            row.update({k:v for k,v in stats.items() if k!="methods"})
            row.update(stats["methods"][m])
            h = heights[m]
            reverse = projections[m][0].reversed_edges
            endpoint = np.abs(h) >= cfg["stereo"]["max_abs_m"] - 1.e-8
            row.update(n_pixels=int(vis.target.sum()), n_valid_z=int((vis.target&np.isfinite(h)).sum()),
                       n_endpoint=int((vis.target&endpoint).sum()),
                       n_reverse0=int(reverse[0].sum()), n_reverse1=int(reverse[1].sum()))
            for label in LAYERS:
                mask = getattr(vis,label) & valid
                row["n_"+label] = int(mask.sum())
                for v in VIEWS:
                    key = label+"_"+v
                    row[key+"_mae"],row[key+"_r"] = brightness(
                        projections[m][1][v], mask, cfg["min_im"])
            rows.append(row)
    return rows


def describe(vals):
    x = [v for v in vals if v is not None]
    if not x:
        return dict(n=0,mean=None,median=None)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite score")
    return dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)))


def changes(paired, key):
    x = [(a[key],b[key]) for a,b in paired if a[key] is not None and b[key] is not None]
    d = [b-a for a,b in x]
    return dict(**describe(d), down=sum(v<0 for v in d),
                tied=sum(v==0 for v in d), up=sum(v>0 for v in d),
                base_mean=describe(a for a,b in x)["mean"],
                candidate_mean=describe(b for a,b in x)["mean"])


def summarize(cfg, rows):
    keys = {(r["site"],r["comparison"],r["method"]):r for r in rows}
    expected = {(site,comp,m) for site in cfg["sites"]
                for comp,methods in comparisons(cfg) for m in methods}
    if set(keys)!=expected or len(keys)!=len(rows):
        raise ValueError("duplicate or missing site/method group")
    summary = dict(independent=False, product=apollo.DTM, reused=cfg["reuse"])
    for group in ("all","excluding_reuse"):
        sites = [s for s in cfg["sites"] if group=="all" or s!=cfg["reuse"]]
        info = summary[group] = dict(n=len(sites),methods={},pairs={})
        for m in cfg["methods"]:
            own = [keys[s,"own",m] for s in sites]
            info["methods"][m] = {k:describe(r[k] for r in own) for k in (*COUNT,*METRICS)}
        for base,cand in cfg["pairs"]:
            comp = base+"_to_"+cand
            paired = [(keys[s,comp,base],keys[s,comp,cand]) for s in sites]
            for a,b in paired:
                for k in ("n_common","n_edges","n_target","n_reference","n_pixels",
                          *["n_"+layer for layer in LAYERS]):
                    if a[k]!=b[k]:
                        raise ValueError("unequal support in pair")
            stats = info["pairs"][comp] = {k:changes(paired,k)
                                            for k in (*HEIGHT,*PHOTO)}
            for k in ("n_common","n_edges",*["n_"+layer for layer in LAYERS]):
                stats[k] = describe(a[k] for a,b in paired)
            # Sign disagreements are descriptive, not additional hypothesis tests.
            for k in ("sampleable_native_mae","visible_native_mae","supported_native_mae"):
                g = "increment_mae_m"
                diff = [(b[k]-a[k],b[g]-a[g]) for a,b in paired
                        if all(r[key] is not None for r in (a,b) for key in (k,g))]
                stats[k+"_vs_increment"] = dict(
                    n=len(diff), base_lower_im_higher_diff=sum(v>0 and w<0 for v,w in diff),
                    candidate_lower_im_higher_diff=sum(v<0 and w>0 for v,w in diff))
    return summary


def run(cfg, out):
    import pyproj
    import rasterio
    import spiceypy
    import torch
    if cfg["independent"] is not False:
        raise ValueError("E004 uses a correlated comparison surface")
    inputs,seals,registry = fieldstudy.sealed_fit(cfg,Path(out))
    rows = []
    for s in cfg["sites"]:
        rows.extend(evaluate(cfg,s,seals[s],inputs.get(s)))
    summary = summarize(cfg,rows)
    modules = fieldstudy.MODULES + ["score_field.py","visibility.py",apollo.PRODUCT/"manifest.json"]
    write_result(cfg,rows,summary,out,modules,extra=dict(
        device="cpu", torch=torch.__version__, spiceypy=spiceypy.__version__,
        gdal=rasterio.__gdal_version__, rasterio=rasterio.__version__,
        pyproj=pyproj.__version__, registry=registry))
    return rows, summary
