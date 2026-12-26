"""Paired scene generation, fit and restart for the E001 design."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from .records import digest, encode
from .scene import Patch


def seed_id(text):
    return int(text.split("-")[-1])


def cases(cfg, split="evaluation"):
    # Traverse textures first to make partial status obvious.
    for scene, view, d, k in product(cfg["roles"][split], cfg["views"],
                                     cfg["diameter_m"], cfg["kinds"]):
        seeds = (cfg["fits"] if view in cfg["repeats_for"] and
                 d == cfg["repeat_diameter_m"] else cfg["fits"][:1])
        for f in seeds:
            yield seed_id(scene), view, d, k, f


def tag(case):
    seed, view, d, k, f = case
    return f"t{seed}_{view}_d{d}_{k}_f{f}"


def make_input(cfg, case):
    seed, view, d, k, _ = case
    angles = cfg["views"][view]
    p = Patch.make(cfg, seed, d)
    independent = np.random.SeedSequence([seed, d, list(cfg["views"]).index(view), 123])
    ims = p.image_stack(k, angles, noise_sd=cfg["noise_sd"], noise_seed=independent)
    return p, angles, np.clip(ims, 0, 1).astype(np.float32)


def fit_signature(cfg, device):
    import torch
    files = {p:digest(Path(__file__).with_name(p)) for p in ("splat.py","series.py","scene.py")}
    data = dict(cfg=cfg, files=files, device=device, torch=torch.__version__, numpy=np.__version__)
    return hashlib.sha256(encode(data).encode("utf-8")).hexdigest()


def read_fit(folder, case, signature):
    with np.load(folder/(tag(case)+".npz"), allow_pickle=False) as result:
        if str(result["signature"]) != signature or str(result["case"]) != tag(case):
            raise ValueError(f"{tag(case)}: cache incompatible, use new output directory")
        return {k:result[k] for k in result.files}


def fit_cache(cfg, folder, device="cpu", *, split="evaluation", shard=0, shards=1):
    import torch
    from .splat import fit_scene
    if not 0 <= shard < shards:
        raise ValueError("invalid shard")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    signature = fit_signature(cfg, device)
    jobs = list(cases(cfg, split))[shard::shards]
    print("Queued", len(jobs), "device", device, signature, flush=True)
    for index, case in enumerate(jobs, start=1):
        target = folder/(tag(case)+".npz")
        if target.is_file():
            read_fit(folder, case, signature)
            continue
        _, angles, ims = make_input(cfg, case)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = fit_scene(ims, angles, cfg["gsd_m"], steps=cfg["steps"],
                           seed=case[-1], device=device, chunk_rows=cfg["chunk_rows"],
                           smooth_weight=cfg["smooth_weight"])
        secs = time.perf_counter()-started
        vram = torch.cuda.max_memory_allocated() if device == "cuda" else 0
        if not all(np.isfinite(result[k]).all() for k in ("opacity", "fitted")):
            raise RuntimeError(tag(case)+" nonfinite training output")
        with target.with_suffix(".partial").open("wb") as stream:
            np.savez_compressed(stream, case=tag(case), signature=signature,
                                fit_seconds=secs, peak_vram_bytes=vram, images=ims, **result)
        os.replace(target.with_suffix(".partial"), target)
        print(index, "/", len(jobs), tag(case), f"{secs:.2f}s", flush=True)
    return signature


if __name__ == "__main__":
    import argparse
    from .records import config
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--split",default="evaluation",choices=["development","evaluation"])
    a=parser.parse_args()
    fit_cache(config("E001"), a.folder, a.device, split=a.split, shard=a.shard, shards=a.shards)
