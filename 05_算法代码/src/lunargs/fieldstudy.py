"""E004. Frozen multi-site development imaging, without reading product heights."""
import csv
import hashlib
import os
from pathlib import Path
import time

import numpy as np

from . import apollo, challenge, matching, rectify, sweep
from .records import ROOT, PROTOCOLS, digest, encode, read_json, write_json

TILES = apollo.DATA/"tiles"
IMG = apollo.SENSOR
CAL = apollo.MODEL
GEO = apollo.DATA/"orbit"
SRC = Path(__file__).resolve().parent
MODULES = [SRC/p for p in ("fieldstudy.py","apollo.py","challenge.py","rectify.py",
           "matching.py","pyramid.py","splat.py","sweep.py")] + [
    TILES/p for p in ("centres.csv","windows.csv","plan.json","a11_tiles.py","tile_checks.py")
] + [CAL/"build.py",GEO/"pushbroom.py",GEO/"scenes.csv",GEO/"kernels.csv",GEO/"fetch_spice.py",
     IMG/"nac.py",IMG/"fetch_nac.py",IMG/"manifest.csv",PROTOCOLS/"E002.json",
     PROTOCOLS/"A11_holdout.json"]


def table(name):
    with (TILES/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def plane(z, target, pitch, huber_m, iterations):
    """Fit a terrain plane with fixed Huber threshold. No external datum."""
    y,x = (np.indices(z.shape)-(np.array(z.shape)-1)[:,None,None]/2)*pitch
    a = np.stack([np.ones_like(z),x,y],axis=-1)
    valid = np.isfinite(z)&target
    if valid.sum()<3 or np.linalg.matrix_rank(a[valid])<3:
        return np.full(z.shape,np.nan)
    A, obs = a[valid], z[valid]
    weight = np.ones(len(obs))
    # Ordinary least squares, then exactly 'iterations' IRLS refinements.
    for _ in range(iterations+1):
        coeff = np.linalg.lstsq(A*weight[:,None],obs*weight,rcond=None)[0]
        weight = np.sqrt(huber_m/np.maximum(np.abs(A@coeff-obs),huber_m))
    return a@coeff


def constant(images, angles, pitch, stereo, target):
    """Uniform-depth control minimizing mean per-window matching cost."""
    levels = sweep.planes(stereo)
    cost = sweep.profile(images,angles,pitch,levels,stereo["window"])
    score = cost[:,target].mean(1)
    if not np.isfinite(score).any() or np.count_nonzero(score==score.min())!=1:
        return np.full(target.shape,np.nan)
    return np.full(target.shape,levels[np.argmin(score)])


def predict(cfg, pair, images):
    """Only images, camera and configuration enter. Estimate first, assess later."""
    from . import pyramid,splat
    grid = cfg["gsd_m"]
    angles = pair.angles_deg
    args = images,angles,grid
    st = cfg["stereo"]
    lim = st["max_abs_m"]
    target = apollo.boxmask(images.shape[1:],cfg["margin_px"])
    z = dict(zero=np.zeros_like(images[0],dtype=float))
    extras = {}
    timings = {}
    def model(names, fn):
        t = time.perf_counter()
        try:
            result, arrays = fn()
            if set(result)!=set(names):
                raise ValueError("estimation schema")
            z.update(result)
            extras.update(arrays)
        except ArithmeticError:
            for name in names:
                z[name] = np.full_like(z["zero"],np.nan)
        timings[names[0]] = time.perf_counter()-t

    def classical():
        match = matching.estimate(*args,min_m=-lim,max_m=lim,step_m=st["increment_m"])
        h = match["height_m"]
        surface = plane(h,target,grid,cfg["huber_m"],cfg["plane_iter"])
        return dict(plane=surface,robust=h),dict(confidence=match["confidence"],
                                                 saturated=match["saturated"])

    def direct():
        f = splat.fit_scene(*args,**cfg["fit"])
        return dict(splat=np.where(f["opacity"]>=cfg["opacity_threshold"],f["mean_m"],np.nan)),{
            "splat_"+k:v for k,v in f.items()}

    def refined():
        options = {**cfg["sensor_assumption"], **st,"chunk_rows":cfg["fit"]["chunk_rows"]}
        p = pyramid.fit_scene(*args,**(options|cfg["fit"]))
        initial = challenge.initialize_coverage(p,grid,options)
        a = cfg["opacity_threshold"]
        return dict(init=np.where(initial>=a,p["init_mean_m"],np.nan),
                    refined=np.where(p["opacity"]>=a,p["mean_m"],np.nan)),{
            "initial_alpha":initial,**{"pyr_"+k:v for k,v in p.items()}}

    wrong = images.copy()
    wrong[1] = images[1,::-1]
    model(["constant"],lambda:(dict(constant=constant(*args,st,target)),{}))
    model(["sweep"],lambda:(dict(sweep=sweep.estimate(*args,st)),{}))
    model(["wrong_rows"],lambda:(dict(wrong_rows=sweep.estimate(wrong,angles,grid,st)),{}))
    model(["robust","plane"],classical)
    model(["splat"],direct)
    model(["init","refined"],refined)
    if set(cfg["methods"])!=z.keys():
        raise ValueError("method count mismatch")
    out = {}
    for k,v in z.items():
        extras["raw_"+k] = v
        out[k] = apollo.clean(np.asarray(v,float),lim)
    return out, extras, timings


def native_windows(tiles, diag, pids, expected, site):
    """Return I/F windows with known native origins. Check before estimation."""
    with (IMG/"manifest.csv").open(encoding="utf8") as f:
        entries = {r["product"]:r for r in csv.DictReader(f)}
    out = []
    for pid in pids:
        path,meta,offset,stride = tiles._label(ROOT/"local/imagery",pid,entries[pid])
        stats = diag["sources"][pid]
        rect = stats["window_sl"]
        dn = tiles._read_dn(path,offset,stride,rect)
        if not (expected[site,pid]==stats["window_sha256"]==hashlib.sha256(dn).hexdigest()):
            raise ValueError("changed native pixel window")
        out.append((np.asarray(tiles.nac.to_iof(dn,meta),float),rect[:2],stats))
    return out


def sealed_fit(cfg, out):
    """Complete all predictions and record their digests before accessing A."""
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tiles = apollo.adapter(TILES,"a11_tiles")
    sites = table("centres.csv")
    if [r["id"] for r in sites]!=cfg["sites"] or len({r["radius_m"] for r in sites})!=1:
        raise ValueError("centre IDs or datums changed")
    expected = {(r["id"],r["pid"]):r["sha256"] for r in table("windows.csv")}
    cfg_hash = hashlib.sha256(encode(cfg).encode()).hexdigest()
    code = {p.relative_to(ROOT).as_posix():digest(p) for p in MODULES}
    base = dict(config=cfg_hash,runtime=challenge.versions(),code=code)
    folder = out/"models"
    folder.mkdir(exist_ok=True,parents=True)
    sealed = {}
    inputs = {}
    with tiles.open_tiles(ROOT/"local",pids=cfg["pids"],
                          radius_m=float(sites[0]["radius_m"])) as reader:
        for i, r in enumerate(sites,1):
            key = r["id"]
            path = folder/(key+".npz")
            try:
                pair, im, model, diag = reader.read(float(r["lon_deg"]),float(r["lat_deg"]))
                raw = native_windows(tiles,diag,cfg["pids"],expected,key)
            except tiles.TileRejected as exc:
                sealed[key] = dict(status=exc.code)
                continue
            stamp = dict(**base,site=key,images=challenge.sha(im),
                         raw=[expected[key,p] for p in cfg["pids"]],
                         b=pair.b.tolist(),A=pair.A.tolist(),model=model)
            signature = hashlib.sha256(encode(stamp).encode()).hexdigest()
            if not path.is_file():
                heights, arrays, times = predict(cfg,pair,im)
                arrays.update(heights)
                hashes = {k:challenge.sha(v) for k,v in arrays.items()}
                with path.with_suffix(".partial").open("wb") as stream:
                    np.savez_compressed(stream,signature=signature,hashes=encode(hashes),
                                        times=encode(times),images=im,**arrays)
                os.replace(path.with_suffix(".partial"),path)
                print(i,"/",len(sites),key,round(sum(times.values()),2),flush=True)
            with np.load(path,allow_pickle=False) as f:
                hashes = {k:challenge.sha(f[k]) for k in f.files
                          if k not in ("signature","hashes","times","images")}
                if (str(f["signature"])!=signature or str(f["hashes"])!=encode(hashes)
                        or not np.array_equal(im,f["images"])):
                    raise ValueError("cached input or prediction changed for "+key)
                heights = {m:f[m] for m in cfg["methods"]}
            sealed[key] = dict(status="ok",signature=signature,hashes=hashes,
                               images=stamp["images"],raw=stamp["raw"])
            inputs[key] = (pair,im,model,raw,heights)
    path = out/"predictions.json"
    if path.exists() and read_json(path)!=sealed:
        raise ValueError("prior prediction registry disagrees")
    write_json(path,sealed)
    return inputs,sealed,digest(path)
