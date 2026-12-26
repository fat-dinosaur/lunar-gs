"""E006 prediction bundles. No truth arrays or cross-world labels enter the solvers."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import hashlib
import json
import os
import platform
import time

import numpy as np
import scipy

from . import matching, terrain
from .challenge import sha
from .records import ROOT, config, digest, encode, read_json, write_json

SRC = Path(__file__).parent
LOCK = SRC.parents[1]/"curvature"/"lock.json"
SOURCES = [SRC/(name+".py") for name in (
    "terrain","matching","challenge","pyramid","pyramid_batch","curvature","cohort"
)] + [LOCK]


@dataclass(frozen=True)
class Job:
    seed: int
    angle: int

    @property
    def key(self):
        return f"s{self.seed}_a{self.angle}"


def plan(cfg, split):
    if split not in ("evaluation","development") or cfg["id"]!="E006":
        raise ValueError("invalid experiment or role")
    ids = cfg["roles"][split]
    if split=="evaluation":
        rng = np.random.default_rng(601207)
        expected = [f"texture-{i}" for i in rng.integers(10000000,100000000,128)]
        if ids!=expected or len(set(ids))!=len(ids):
            raise ValueError("terrain roster changed")
        old = config("E003")["roles"]
        if set(ids).intersection(old["evaluation"]+old["development"]):
            raise ValueError("reused formal terrain")
    elif ids!=["texture-3","texture-9"]:
        raise ValueError("development roster changed")
    if set(cfg["methods"])!={"robust","init_mean","pyramid",*cfg["variants"]}:
        raise ValueError("incomplete method manifest")
    return [Job(int(s.split("-")[1]),a) for s in ids for a in cfg["half_angles_deg"]]


def signatures(cfg):
    prior = read_json(LOCK)
    source = {p.relative_to(ROOT).as_posix():digest(p) for p in SOURCES}
    for p in SOURCES:
        if p.name in prior["files"] and digest(p)!=prior["files"][p.name]:
            raise ValueError("frozen development file mismatch: "+p.name)
    if any(v!=prior["methods"][k] for k,v in cfg["variants"].items()):
        raise ValueError("variant not as developed")
    return source


def runtime(cfg):
    import torch
    if cfg["device"]!="cuda" or not torch.cuda.is_available():
        raise ValueError("E006 requires CUDA for numerical comparability")
    torch.set_num_threads(cfg["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    return dict(device=cfg["device"],threads=torch.get_num_threads(),
                card=torch.cuda.get_device_name(),torch=str(torch.__version__),
                cuda=torch.version.cuda, python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__)


def keyhash(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def indices(cfg):
    cases = list(product(cfg["diameter_m"], sorted(cfg["lights"]), cfg["kinds"]))
    # Match the acquisition order of the locked development run.
    cases.sort(key=lambda x:(x[0],x[1]!="fixed",cfg["kinds"].index(x[2])))
    order = np.random.default_rng(cfg["reorder_seed"]).permutation(len(cases))
    return [cases[i] for i in order]


def make_input(cfg, job):
    a = job.angle
    sensor = terrain.Sensor(**cfg["sensor"])
    data = []
    for d,light,w in indices(cfg):
        scene = terrain.Terrain.make(job.seed,d,n=cfg["n"],gsd_m=cfg["gsd_m"])
        _,image = scene.observe(w,[-a,a],sensor=sensor,noise_seed=(job.seed<<8)+d,
                                sun_offsets_deg=[(0,0),cfg["lights"][light]])
        data.append(image)
    return np.ascontiguousarray(np.stack(data),dtype="<f4")


def infer(cfg, images, angles):
    from . import curvature, pyramid_batch
    import torch
    steps = dict(**cfg["fit"], device=cfg["device"], noise_sd=cfg["sensor"]["noise_sd"],
                 detector_sigma_px=cfg["sensor"]["detector_sigma_px"])
    g = cfg["gsd_m"]
    methods,extra,times = {},{},{}
    def timed(key,fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times[key] = time.perf_counter()-start
        return result
    def classic(image):
        try:
            return matching.estimate(image,angles,g,**cfg["stereo"])["height_m"]
        except ArithmeticError:
            return np.full(image.shape[1:],np.nan)
    methods["robust"] = timed("robust",lambda:np.stack([classic(im) for im in images]))
    start = {}
    for name,kw in [("pyramid",{})]+list(cfg["variants"].items()):
        fit = pyramid_batch.fit_scene_batch if name=="pyramid" else curvature.fit_scene_batch
        try:
            result = timed(name,lambda:fit(images,angles,g,**steps,**kw))
        except ArithmeticError:
            # Whole affected method/batch is unavailable, no retry with altered options.
            methods[name] = np.full_like(methods["robust"],np.nan)
            continue
        for key in ("init_m","init_mean_m"):
            if key in start and not np.array_equal(start[key],result[key],equal_nan=True):
                raise ValueError("non-identical initial geometry")
            start[key] = result[key]
        if "init_opacity" in result:
            if "alpha0" in extra and not np.array_equal(extra["alpha0"],result["init_opacity"],
                                                         equal_nan=True):
                raise ValueError("non-identical initial readout")
            extra["alpha0"] = result["init_opacity"]
        methods[name] = np.where(result["opacity"]>=cfg["opacity_min"],result["mean_m"],np.nan)
        extra["opacity_"+name] = result["opacity"]
        extra["centers_"+name] = result["centers_m"]
        if name=="curvature":
            extra.update({k:result[k] for k in ("fitted","information","weight")})
    if "alpha0" in extra:
        methods["init_mean"] = np.where(extra["alpha0"]>=cfg["opacity_min"],start["init_mean_m"],np.nan)
    else:
        methods["init_mean"] = np.full_like(methods["robust"],np.nan)
    extra.update(start)
    if set(methods)!=set(cfg["methods"]):
        raise ValueError("method roster changed")
    return {**methods,**extra},times


def store(path,job,sig,images,arrays,times):
    info = dict(key=job.key,signature=sig,images=sha(images),
                hashes={k:sha(v) for k,v in arrays.items()})
    partial = path.with_suffix(".partial")
    with partial.open("wb") as f:
        np.savez(f,meta=encode(info),times=encode(times),images=images,**arrays)
    os.replace(partial,path)


def checked(path,job,sig,cfg,*,full=True):
    with np.load(path,allow_pickle=False) as f:
        info = json.loads(str(f["meta"]))
        timing = json.loads(str(f["times"]))
        if (info["key"]!=job.key or info["signature"]!=sig
            or set(info["hashes"])!=set(f.files)-{"meta","times","images"}
            or not set(cfg["methods"]).issubset(info["hashes"])):
            raise ValueError("invalid prediction signature: "+job.key)
        shape = len(indices(cfg)),cfg["n"],cfg["n"]
        if full:
            x = f["images"]
            if x.shape!=(shape[0],2,*shape[1:]) or sha(x)!=info["images"]:
                raise ValueError("changed input array")
        methods = {}
        for name,expected in info["hashes"].items():
            if name not in cfg["methods"] and not full:
                continue
            value = f[name]
            if sha(value)!=expected:
                raise ValueError("changed output array: "+name)
            if name in cfg["methods"]:
                if value.shape!=shape:
                    raise ValueError("shape mismatch")
                methods[name] = value
    return info,methods,timing


def sealed(cfg,out,split):
    jobs = plan(cfg,split)
    context = dict(split=split,runtime=runtime(cfg),code=signatures(cfg),config=keyhash(cfg))
    sig = keyhash(context)
    out = Path(out)
    folder = out/"bundles"
    folder.mkdir(parents=True,exist_ok=True)
    path = out/"sealed.json"
    if path.exists() and read_json(path)["signature"]!=sig:
        raise ValueError("incompatible sealed batch")
    print(split,len(jobs),"bundles",sig,flush=True)
    locks = {}
    totals = {}
    for i,job in enumerate(jobs,1):
        file = folder/(job.key+".npz")
        hit = file.exists()
        if not hit:
            if path.exists():
                raise ValueError("missing sealed bundle")
            inputs = make_input(cfg,job)
            arrays,seconds = infer(cfg,inputs,[-job.angle,job.angle])
            store(file,job,sig,inputs,arrays,seconds)
        info,_,seconds = checked(file,job,sig,cfg)
        for k,v in seconds.items():
            totals[k] = totals.get(k,0.)+v
        locks[job.key] = info
        if not hit or i%32==0:
            print(i,len(jobs),job.key,round(sum(seconds.values()),3),"cached" if hit else "new",flush=True)
    if {p.stem for p in folder.glob("*.npz")}!=set(locks):
        raise ValueError("unexpected cache files")
    registration = dict(signature=sig,context=context,bundles=locks)
    if path.exists() and read_json(path)!=registration:
        raise ValueError("registry mismatch")
    write_json(path,registration)
    return jobs,registration,dict(**context["runtime"],signature=sig,split=split,
                                  registry=digest(path),fit_seconds=totals)


def cases(cfg, out, jobs, seals):
    if read_json(Path(out)/"sealed.json")!=seals or jobs!=plan(cfg,seals["context"]["split"]):
        raise ValueError("predictions have not been frozen")
    for job in jobs:
        p = Path(out)/"bundles"/(job.key+".npz")
        info,fields,_ = checked(p,job,seals["signature"],cfg,full=False)
        if info!=seals["bundles"][job.key]:
            raise ValueError("sealed estimate mismatch")
        yield job,fields
