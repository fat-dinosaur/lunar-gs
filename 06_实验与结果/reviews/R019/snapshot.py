"""Verify the public Git snapshot. Extract only the two camera definitions for synthetic checks."""
import ast
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform
from subprocess import run, PIPE
from types import SimpleNamespace

import numpy as np

from probes import image

REV = "312f58fccab628f1dfa6ee13353a74e0f61ac755"
FREEZE = "771457a17cf3542c9c4f72f55cd066a7b7e149f6e38f4e2ca2eb29c08021bea7"
PREFIX = "02_高斯泼溅学习/"
STUDY = "renderer_confirmation/"


def digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def git_file(name):
    cmd = ["git", "show", f"{REV}:{PREFIX}{name}"]
    return run(cmd, stdout=PIPE, check=True).stdout


def camera_defs(code, selected, env):
    wanted = [node for node in ast.parse(code).body
              if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in selected]
    assert {n.name for n in wanted} == selected
    exec(compile(ast.Module(wanted, type_ignores=[]), "<frozen_camera>", "exec"), env)


def check(terrain_path):
    source = git_file(STUDY+"freeze.json")
    assert digest(source) == FREEZE
    frozen = json.loads(source)
    data = {name: git_file(name) for name in frozen["source"]}
    assert {name: digest(raw) for name, raw in data.items()} == frozen["source"]
    versions = {k: platform.python_version() if k == "python" else metadata.version(k)
                for k in frozen["runtime"]}
    assert versions == frozen["runtime"]
    cfg = json.loads(data[STUDY+"protocol.json"])
    path = Path(terrain_path).resolve(strict=True)
    assert path.parts[-4:] == ("05_算法代码", "src", "lunargs", "terrain.py")
    terrain = digest(path.read_bytes())
    assert terrain == cfg["terrain_sha256_lf"]
    dev = json.loads(git_file(STUDY+"development.json"))
    assert (dev["freeze"], dev["jobs"], dev["signed_arms"], dev["grids"]) == (FREEZE, 48, 960, 1920)
    assert dev["terrain_numbers"] == [3, 9] and dev["formal_inference"] is None
    assert cfg["min_gain_L"] == .02 and cfg["min_gain_J"] == .01 and cfg["max_degradation"] == .01
    assert cfg["minimum_L_wins"] == 6 and cfg["required_successes"] == 26
    return data, dict(revision=REV, freeze=FREEZE, generator_lf=terrain, sources=len(data),
                      versions=versions, public_development_only=True)


def frozen_probe(data):
    # No module-level code, fitting routine, initialization, generator or scoring call is executed.
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = dict(torch=torch, F=F, math=math)
    camera_defs(data["fair_ablation/control.py"], {"Pull", "intersect", "segments"}, env)
    camera_defs(data["factorial/solver.py"], {"Layers"}, env)
    opts = SimpleNamespace(detector_sigma_px=.65, sigma_xy_px=.5)
    d = np.cos(np.arange(64)*np.pi/2+.21)
    g = .4+.2*d
    area = np.s_[:, 8:56, 8:56]
    results = {}
    for angle in (4, 16):
        cam = env["Pull"](64, 64, (-angle, angle), opts, 6.)
        splat = env["Layers"](cam)
        gray = torch.tensor(np.repeat(g[:, None], 64, axis=1), dtype=torch.float32)
        errors, pairs = [], []
        for value in (0., .125, -.125):
            z = torch.tensor(value*np.repeat(d[:, None], 64, axis=1), dtype=torch.float32)
            gs = splat(z, gray).numpy()[area]
            pull = cam(z[None], gray[None])[0][0].numpy()[area]
            independent = np.stack([image(value*d, g, a) for a in (-angle, angle)])[area]
            errors.append(float(np.max(abs(gs-independent))))
            pairs.append((gs, pull))
        flat = float(np.max(abs(pairs[0][0]-pairs[0][1])))
        gs_change = float(np.mean(pairs[1][0]-pairs[0][0], dtype=float))
        pull_change = float(np.max(abs(pairs[1][1]-pairs[0][1])))
        assert flat < 2.e-6 and max(errors) < 2.e-6
        assert gs_change > .002 and pull_change < 2.e-6
        results[str(angle)] = dict(independent_peak_difference=max(errors), flat_difference=flat,
                                   gs_change_mean=gs_change, pull_change_peak=pull_change)
    return results


def order_probe(data):
    """Short 32x32 artificial probe at steps 1 and 7. No protocol images or fit jobs."""
    from itertools import product
    from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
    import torch
    import torch.nn.functional as F
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    env = dict(torch=torch, F=F, math=math, np=np, gaussian_filter=gaussian_filter,
               map_coordinates=map_coordinates, uniform_filter=uniform_filter,
               SimpleNamespace=SimpleNamespace, GSD=.5, MAXIMUM=6., NOISE=.015, STEPS=(1, 7))
    camera_defs(data["fair_ablation/control.py"], {"Pull", "intersect", "segments"}, env)
    camera_defs(data["factorial/solver.py"],
                {"Layers", "Scene", "camera", "scan", "guidance", "cosine", "hessian"}, env)
    rng = np.random.default_rng(27091)
    y, x = np.mgrid[:32, :32]
    material = .43+.11*np.sin(.41*x+.29*y)+.07*np.cos(.75*x-.12*y)
    frames = np.stack((material, .8*np.roll(material, 1, axis=1)))
    frames += .008*rng.standard_normal(frames.shape)
    arms = list(product(("gs", "pull"), (0, 1), (0, 1), (0, 1)))
    arms += [("none", 1, a, h) for a, h in product((0, 1), repeat=2)]
    out = {}
    for angle in (4, 16):
        scene = env["Scene"](frames.astype("<f4"), angle)
        start = scene.z0.numpy().copy()*.5
        snapshots, reverse, cut = {}, 0., 0.
        for arm in arms:
            snapshots[arm] = scene.fit(*arm, 1, 1, checkpoints=(1, 7))
        for arm in reversed(arms):
            retrial = scene.fit(*arm, 1, 1, checkpoints=(1, 7))
            for step in (1, 7):
                reverse = max(reverse, float(abs(snapshots[arm][step]-retrial[step]).max()))
            r, t, a, h = arm
            if r != "none":
                dropped = scene.fit(*arm, 1, 1, checkpoints=(1, 7), detached=True)
                for step in (1, 7):
                    z = snapshots["none", 1, a, h][step]
                    cut = max(cut, float(abs(dropped[step]-z).max()))
            elif h == 0:
                assert all(np.array_equal(start, retrial[j]) for j in (1, 7))
        curvature = float(abs(snapshots["none", 1, 0, 1][7]-start).max())
        assert reverse == cut == 0. and curvature > 0
        out[str(angle)] = dict(reverse_order_max_m=reverse, detached_vs_none_max_m=cut,
                               curvature_only_peak_m=curvature)
    return out
