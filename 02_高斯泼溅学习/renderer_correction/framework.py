"""Only pinned definitions from Git. Single CPU and no experiment imports."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_info

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if (torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
        or any(row["num_threads"] != 1 for row in threadpool_info())):
    raise RuntimeError("start a new single-thread CPU process")

HERE = Path(__file__).resolve().parent
LOCK = "45b1eb5af3d441b45e6b83a318c82a72df10548e22c0a0c3747fbee0d8bc8043"
cfg = (HERE/"plan.json").read_bytes()
if hashlib.sha256(cfg).hexdigest() != LOCK:
    raise ValueError("different preregistration")
PLAN = json.loads(cfg)


def pinned(file, names, env):
    commit = PLAN["parent"] if file.endswith("row_splat.py") else PLAN["source"]
    oid = PLAN["blobs"][file]
    def git(*args):
        return subprocess.check_output(["git", "--no-lazy-fetch", *args], cwd=HERE)
    if git("rev-parse", commit+":02_高斯泼溅学习/"+file).decode().strip() != oid:
        raise ValueError(file)
    tree = ast.parse(git("cat-file", "blob", oid).decode("utf-8-sig"), filename=file)
    found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names.split()]
    if set(names.split()) != {n.name for n in found}:
        raise ValueError("missing definition")
    if file.startswith("factorial"):
        for n in tree.body:
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ("(GSD, NOISE, MAXIMUM)", "STEPS"):
                found.insert(0, n)
    exec(compile(ast.Module(body=found, type_ignores=[]), file, "exec"), env)
    return found


def load():
    env = dict(torch=torch, F=F, math=math, SimpleNamespace=SimpleNamespace, np=np,
               gaussian_filter=gaussian_filter, map_coordinates=map_coordinates,
               uniform_filter=uniform_filter, copy=copy.copy)
    pinned("fair_ablation/control.py", "segments intersect Pull", env)
    defs = pinned("factorial/solver.py", "camera Layers scan guidance cosine hessian Scene", env)
    pinned("renderer_nullspace/row_splat.py", "before_psf row_camera detector material RowSplat", env)
    # Clone only fit, appending a wall timestamp after each completed checkpoint.
    scene, = [n for n in defs if isinstance(n, ast.ClassDef) and n.name == "Scene"]
    fit, = [n for n in scene.body if isinstance(n, ast.FunctionDef) and n.name == "fit"]
    timed = copy.deepcopy(fit)
    timed.name = "timed"
    checkpoints, = [n for n in ast.walk(timed) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == "step in checkpoints"]
    assert ast.unparse(checkpoints.body[-1]).startswith("outputs[step] =")
    checkpoints.body.extend(ast.parse("self.times.append(clock())").body)
    env["clock"] = time.perf_counter_ns
    exec(compile(ast.fix_missing_locations(ast.Module(body=[timed], type_ignores=[])),
                 "fit_with_clock", "exec"), env)
    return SimpleNamespace(**{k: v for k, v in env.items() if not k.startswith("_")})


base = load()


def vertical(cam, a):
    k = cam.vertical
    return F.conv2d(a[:, None], k, padding=(2, 0))[:, 0]


def blur_y(cam, a):
    return vertical(cam, a)/vertical(cam, torch.ones_like(a))


class Mass:
    """Original Gaussian footprints, no optical thickness or z bins."""
    def __init__(self, cam, post):
        self.cam, self.post = cam, post
        self.c, self.s = cam.c[0], cam.s[0]
        self.offset = torch.arange(-2, 3)
        self.rows = torch.arange(cam.h)[None, :, None, None]*cam.w

    def __call__(self, z, g):
        cam = self.cam
        w, h = cam.w, cam.h
        mid = (w-1)/2
        u = mid+(cam.q-mid)*self.c-z*self.s
        col = u.round().long()[..., None]+self.offset
        a = torch.exp(-.5*((u[..., None]-col)/(.5*self.c[..., None])).square())
        a = a*((col >= 0) & (col < w))
        index = (col.clamp(0, w-1)+self.rows).flatten(1)
        values = torch.stack([a, a*g[..., None]]).flatten(2)
        out = z.new_zeros(2, 2, h*w)
        out.scatter_add_(2, index[None].expand_as(values), values)
        m, e = out.view(2, 2, h, w).unbind()
        if self.post:
            proj = blur_y(cam, e/m.clamp_min(1.e-8))
        else:
            proj = vertical(cam, e)/vertical(cam, m).clamp_min(1.e-8)
        return base.detector(cam, proj)


class Post:
    """Layers per row first, then normalized vertical mixing and the detector."""
    def __init__(self, cam):
        self.cam = cam
        self.row = base.Layers(base.row_camera(cam))

    def __call__(self, z, g):
        return base.detector(self.cam, blur_y(self.cam, self.row(z, g)))


class Trial(base.Scene):
    def __init__(self, images):
        super().__init__(images, 20.)
        self.models = dict(layers=self.gs, post=Post(self.cam), prototype=base.RowSplat(self.cam, base.Layers),
                           mass=Mass(self.cam, False), mass_post=Mass(self.cam, True))
        self.fixed = False

    def solve(self, grad, filt):
        change = super().solve(grad, filt)
        if self.fixed and filt is self.inv_g:
            change.zero_()
        return change

    def run(self, method, material, steps=100):
        self.fixed = material == "fixed"
        mode = "pull" if method == "pull" else "gs"
        if mode == "gs":
            self.gs = self.models[method]
        self.times = []
        checkpoints = tuple(range(1, steps+1))
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        out = base.timed(self, mode, 0, True, True, 0, 0, checkpoints=checkpoints)
        used = time.process_time_ns()-cpu
        assert len(out) == len(self.times) == steps
        return out, np.array(self.times, dtype=np.int64)-start, used
