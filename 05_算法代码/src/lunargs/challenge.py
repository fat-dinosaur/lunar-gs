"""E003 source generation, isolated estimation, validation and resumable shards."""
import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from . import matching, sweep
from .records import config, digest, encode, ROOT
from .terrain import Terrain, Sensor

MODULES = ["terrain.py","pyramid.py","splat.py","sweep.py","matching.py","challenge.py"]


@dataclass(frozen=True)
class Displaced(Terrain):
    """Rightward displacement in view 2 before pixel integration and noise."""
    shift: float = 0.

    def _rays(self, kind, u, y, angle):
        return super()._rays(kind, u-self.gsd*self.shift if angle>0 else u, y, angle)


def plan(cfg, split="evaluation"):
    if split not in ("evaluation","development"):
        raise ValueError("unknown split")
    seeds = [int(s.split("-")[-1]) for s in cfg["roles"][split]]
    if len(seeds)!=len(set(seeds)) or len(cfg["methods"])!=len(set(cfg["methods"])):
        raise ValueError("repeated seed or method")
    out = {}
    names = set()
    for condition in cfg["conditions"]:
        k = condition["key"]
        if k in names or not k.isalpha() or not k.isascii():
            raise ValueError("invalid or duplicate condition")
        names.add(k)
        if not (condition["angles"][0] < 0 < condition["angles"][1]):
            raise ValueError("negative then positive view required")
        count = condition["seed_count"]
        if count < 1 or (split=="evaluation" and count>len(seeds)):
            raise ValueError("invalid block count")
        for seed in seeds[:count]:
            for d in condition["diameters"]:
                if d not in cfg["diameter_m"] or not isinstance(d,int) or not 0<d<256:
                    raise ValueError("invalid diameter")
                for kind in cfg["kinds"]:
                    key = (k, seed, d, kind)
                    if key in out or kind not in ("P","M","F"):
                        raise ValueError("invalid or duplicated case")
                    out[key] = condition
    return out


def tag(key):
    return "_".join(map(str,key))


def generate(cfg, key, condition):
    name, seed, d, world = key
    if name!=condition["key"]:
        raise ValueError("condition mismatch")
    scene = Displaced(seed, d, cfg["n"], cfg["gsd_m"], condition["shift_px"])
    sensor = Sensor(**cfg["sensor"],noise_sd=condition["noise_sd"])
    _, images = scene.observe(world, condition["angles"], sensor=sensor,
                              noise_seed=(seed<<8)+d,
                              sun_offsets_deg=[(0,0),condition["delta_light_deg"]])
    return scene, np.ascontiguousarray(images.astype("<f4"))


def sha(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(encode([list(a.shape),a.dtype.str]).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def versions():
    import torch
    return dict(torch=str(torch.__version__), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__,
                threads=torch.get_num_threads(), device="cpu")


def signature(cfg):
    inputs = {p:digest(Path(__file__).with_name(p)) for p in MODULES}
    return hashlib.sha256(encode(dict(cfg=cfg,inputs=inputs,
                                      runtime=versions())).encode()).hexdigest()


def initialize_coverage(fit, gsd, opts):
    """Re-read nadir opacity for the *initial* height, before any refinement."""
    import torch
    from . import pyramid
    h = torch.as_tensor(fit["init_m"])/gsd
    with torch.no_grad():
        im, alpha = pyramid._Splat(*h.shape,[0.],pyramid._Options(**opts))(h,h,camera=False)
        if not np.allclose((gsd*im[0]).numpy(),fit["init_mean_m"],rtol=1.e-5,atol=1.e-6):
            raise AssertionError("initial readout mismatch")
        return alpha[0].numpy()


def infer(images, angles, gsd, noise_sd, detector_sigma_px, fit_options, stereo, threshold):
    """Image-estimation boundary. No labels, terrain objects or scene IDs."""
    from . import pyramid, splat
    inputs = (images, angles, gsd)
    shape = images.shape[1:]
    fields = {"zero":np.zeros(shape)}
    status = {"zero":"ok"}
    times = {"zero":0.}
    def attempt(methods, compute):
        start = perf_counter()
        try:
            out = compute()
            if set(out)!=set(methods) or any(np.shape(z)!=shape for z in out.values()):
                raise ValueError("unrecognized reconstruction schema")
            for name, z in out.items():
                fields[name] = np.asarray(z)
                status[name] = "ok" if np.isfinite(z).any() else "empty"
        except (ArithmeticError, RuntimeError) as e:
            # Preserve predictable numerical failures without inventing heights.
            # Programming and configuration errors must stop the experiment.
            if isinstance(e,RuntimeError) and not any(
                    k in str(e).lower() for k in ("nonfinite","non-finite","diverg")):
                raise
            for name in methods:
                fields[name] = np.full(shape, np.nan)
                status[name] = "failed_"+type(e).__name__
        times[methods[0]] = perf_counter()-start

    attempt(["sweep"], lambda:dict(sweep=sweep.estimate(*inputs,stereo)))
    extent = stereo["max_abs_m"]
    attempt(["robust"], lambda:dict(robust=matching.estimate(
        *inputs,min_m=-extent,max_m=extent,step_m=stereo["increment_m"])["height_m"]))

    def naive():
        pred = splat.fit_scene(*inputs, **fit_options)
        return dict(splat=np.where(pred["opacity"]>=threshold,pred["mean_m"],np.nan))
    attempt(["splat"], naive)

    def staged():
        opts = dict(noise_sd=noise_sd,detector_sigma_px=detector_sigma_px,
                    chunk_rows=fit_options["chunk_rows"])
        fit = pyramid.fit_scene(*inputs, **fit_options, noise_sd=noise_sd,
                                detector_sigma_px=detector_sigma_px)
        alpha = initialize_coverage(fit,gsd,opts)
        return dict(init=fit["init_m"], centers=fit["centers_m"],
                    init_mean=np.where(alpha>=threshold,fit["init_mean_m"],np.nan),
                    refined=np.where(fit["opacity"]>=threshold,fit["mean_m"],np.nan))
    attempt(["refined","init","init_mean","centers"], staged)
    return fields, status, times


def save(folder, key, signature, images, fields, status, times):
    values = dict(signature=signature, tag=tag(key), image=sha(images),
                  elapsed=sum(times.values()))
    for method, z in fields.items():
        if np.isinf(z).any():
            raise ValueError("unmarked infinite height")
        values.update({method:z,"digest_"+method:sha(z),"status_"+method:status[method]})
    values.update({"seconds_"+name:t for name,t in times.items()})
    file = folder/(tag(key)+".npz")
    with file.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(file.with_suffix(".partial"), file)


def load(file, cfg, key, sig, images):
    with np.load(file,allow_pickle=False) as record:
        if (str(record["signature"])!=sig or str(record["image"])!=sha(images)
                or str(record["tag"])!=tag(key)):
            raise ValueError("stale input: "+tag(key))
        fields, status = {},{}
        for method in cfg["methods"]:
            z = record[method]
            if (sha(z)!=str(record["digest_"+method]) or z.shape!=images.shape[1:]
                    or np.isinf(z).any()):
                raise ValueError("invalid output: "+method)
            fields[method] = z
            status[method] = str(record["status_"+method])
            if (status[method]=="ok") != bool(np.isfinite(z).any()):
                raise ValueError("invalid method status")
        elapsed = float(record["elapsed"])
    return fields, status, elapsed


def groups(cfg, folder, *, split="evaluation", shard=0, shards=1):
    import torch
    if not 0<=shard<shards:
        raise ValueError("invalid shard")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    sig = signature(cfg)
    jobs = list(plan(cfg,split).items())[shard::shards]
    print(split, "scheduled",len(jobs),"signature",sig,flush=True)
    for i,(key,condition) in enumerate(jobs,1):
        scene, images = generate(cfg,key,condition)
        file = folder/(tag(key)+".npz")
        resume = file.exists()
        if not resume:
            fields, status, times = infer(images, condition["angles"], cfg["gsd_m"],
                condition["noise_sd"],cfg["sensor"]["detector_sigma_px"],
                cfg["fit"],cfg["stereo"],cfg["opacity_min"])
            save(folder,key,sig,images,fields,status,times)
        fields, status, elapsed = load(file,cfg,key,sig,images)
        if not resume:
            print(i,"/",len(jobs),tag(key),f"{elapsed:.2f}s",flush=True)
        yield key, scene, fields, status, sha(images), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--split",choices=["evaluation","development"],default="development")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    dst = args.directory.resolve()
    if not dst.is_relative_to((ROOT/"local/04_训练输出").resolve()):
        raise ValueError("run shards under local/04_训练输出")
    for _ in groups(config("E003"),dst,split=args.split,shard=args.shard,shards=args.shards):
        pass


if __name__=="__main__":
    main()
