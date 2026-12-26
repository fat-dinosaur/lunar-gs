"""Frozen E001 analysis. Ground truth enters only after all fitting."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import metrics, series, sweep
from .records import write_result


def blank(x):
    return float(x) if np.isfinite(x) else None


def assess(cfg, case, fit, pred, truth, patch):
    seed, view, d, kind, init = case
    n, unit, margin = cfg["n"],cfg["gsd_m"],cfg["margin_px"]
    target = np.zeros((n,n),bool)
    target[margin:-margin,margin:-margin] = True
    common = target & np.logical_and.reduce([np.isfinite(v) for v in pred.values()])
    surface = metrics.compare_surfaces(truth,pred,target=target)
    slope = lambda z: metrics.slope_degrees(z,dx_m=unit,dy_m=unit,valid=common)
    grade = metrics.compare_surfaces(slope(truth),{k:slope(z) for k,z in pred.items()},
                                     target=metrics.slope_support(common))
    # Report a separate, more conservative sample-count rule, without
    # changing the preregistered E001 synthetic measurement rule.
    strict = metrics.compare_crater_depths(
        truth,pred,target=target,center_rc=((n-1)/2+patch.center[1]/unit,
                                            (n-1)/2+patch.center[0]/unit),
        radius_m=patch.radius,dx_m=unit,dy_m=unit,floor_fraction=cfg["floor_radius_ratio"],
        rim_band=tuple(cfg["rim_band"]))
    rim, floor = patch.regions()
    if np.any((rim|floor) & ~target):
        raise ValueError("target excludes a measurement zone")
    shared_depth = lambda z: patch.measure(np.where(common,z,np.nan),cfg["require_region_fraction"])
    gt = shared_depth(truth)
    rmse = np.sqrt(np.mean(np.square(fit["fitted"].astype(float)-fit["images"])))
    for name, h in pred.items():
        stats = surface.methods[name]
        depth = shared_depth(h)
        edge = float(np.mean(np.abs(h[common])>=cfg["stereo"]["max_abs_m"]-1.e-8)) if name=="sweep" else None
        is_splat = name in ("mean","median","mode")
        yield dict(texture=seed,views=view,diameter_m=d,kind=kind,init=init,method=name,
                   truth_m=blank(gt),depth_m=blank(depth),depth_ae_m=blank(abs(depth-gt)),
                   measured=int(np.isfinite(depth)),strict_status=strict.status,
                   n_floor=int((floor&common).sum()),n_rim=int((rim&common).sum()),
                   coverage=stats.coverage,n_common=surface.n_common,
                   bias_m=blank(stats.common.bias),mae_m=blank(stats.common.mae),
                   rmse_m=blank(stats.common.rmse),slope_mae_deg=blank(grade.methods[name].common.mae),
                   image_rmse=float(rmse) if is_splat else None,edge_fraction=edge)


def avg(group,field):
    v = [r[field] for r in group if r[field] is not None]
    return float(np.mean(v)) if v else None


def compare(rows, first, left="mean", right="median", strict=False, kind="P", view="wide"):
    chosen = [r for r in rows if r["views"]==view and r["kind"]==kind and r["init"]==first
              and (not strict or r["strict_status"]=="ok")]
    def pick(method):
        return {(r["texture"],r["diameter_m"]):r["depth_ae_m"] for r in chosen if r["method"]==method}
    a, b = pick(left), pick(right)
    keys = sorted(k for k in a.keys() & b.keys() if a[k] is not None and b[k] is not None)
    if not keys:
        return None
    x = metrics.paired_cluster_bootstrap([a[k] for k in keys],[b[k] for k in keys],
                                         [k[0] for k in keys],n_boot=10000,seed=606)
    return dict(delta_m=x.delta,low_m=blank(x.low),high_m=blank(x.high),n_pairs=x.n_pairs,
                n_textures=x.n_clusters, baseline=left,candidate=right)


def summarize(cfg, rows):
    first = cfg["fits"][0]
    groups = defaultdict(list)
    scales = defaultdict(list)
    repeated = defaultdict(list)
    for r in rows:
        key = (r["kind"],r["views"],r["method"])
        if r["init"] == first:
            groups[key].append(r)
            scales[key+(r["diameter_m"],)].append(r)
        if (r["method"] in ("mean","median","mode") and r["views"] in cfg["repeats_for"]
                and r["diameter_m"]==cfg["repeat_diameter_m"] and r["measured"]):
            repeated[(r["kind"],r["method"],r["texture"])].append(r["depth_m"])
    def table(g):
        out = []
        for k,rr in sorted(g.items()):
            rec = dict(kind=k[0],views=k[1],method=k[2],n=len(rr),
                       measured=sum(r["measured"] for r in rr),
                       strict=sum(r["strict_status"]=="ok" for r in rr))
            if len(k)>3:
                rec["diameter_m"]=k[3]
            for f in ["depth_m","depth_ae_m","coverage","mae_m","rmse_m","bias_m","slope_mae_deg",
                      "image_rmse","edge_fraction"]:
                rec[f]=avg(rr,f)
            out.append(rec)
        return out
    rep = defaultdict(list)
    for (k,m,_),v in repeated.items():
        if len(v)==len(cfg["fits"]):
            rep[k+"_"+m].append(float(np.ptp(v)))
    return {"primary":compare(rows,first),"primary_strict":compare(rows,first,strict=True),
            "n_fits":len(list(series.cases(cfg))), "n_rows":len(rows),
            "by_kind":table(groups),"by_size":table(scales),
            "median_init_range_m":{k:float(np.median(v)) for k,v in rep.items()},
            "secondary":{k:compare(rows,first,left="mean",right=k)
                         for k in ["mode","sweep","zero"]}}


def run(cfg, out, device="cpu"):
    import torch
    cache = Path(out)/"cache"
    signature=series.fit_cache(cfg,cache,device)
    rows, seconds, vram = [], 0., 0
    for case in series.cases(cfg):
        saved=series.read_fit(cache,case,signature)
        patch, angles, ims=series.make_input(cfg,case)
        if not np.array_equal(saved["images"],ims):
            raise ValueError(f"{series.tag(case)}: image mismatch")
        traditional=sweep.estimate(ims,angles,cfg["gsd_m"],cfg["stereo"])
        pred={k:np.where(saved["opacity"]>=cfg["opacity_threshold"],saved[k+"_m"],np.nan)
              for k in ["mean","median","mode"]}
        pred.update(sweep=traditional,zero=np.zeros_like(traditional))
        rows.extend(assess(cfg,case,saved,pred,patch.ground(case[3]),patch))
        seconds += float(saved["fit_seconds"])
        vram = max(vram, int(saved["peak_vram_bytes"]))
    stats = summarize(cfg,rows)
    write_result(cfg,rows,stats,out,["evaluate.py","series.py","splat.py","scene.py",
                 "metrics.py","sweep.py"],extra=dict(torch=torch.__version__,device=device,
                 sum_fit_seconds=round(seconds,3),peak_vram_bytes=vram,cache_signature=signature))
    return rows,stats
