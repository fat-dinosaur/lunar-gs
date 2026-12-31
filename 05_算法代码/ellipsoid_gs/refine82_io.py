"""R403 只读白名单、独占落盘与 E012 后端，几何单位米。"""
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "OMP_THREAD_LIMIT", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import psutil
import torch

import stereo78 as api
import stereo78_read as reader
import refine82 as algorithm
import field

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
HOME = ROOT/"06_实验与结果/reviews/R403"
UP = HOME.parent/"R401"
sys.path.insert(0, str(HOME.parent/"R387"))
import evidence as e
from evidence import need, sha, load, save, pack, unpack, CROP

ROLES = ("old", "row", "classic", "free", "photo", "open", "plane", "group", "pin", "no_anchor", "strict")
TRAIN = ("group", "classic", "row", "pin", "free", "photo")
EXTRA = ("freeze", "gray", "mean", "double", "mix")
JOBS = TRAIN+EXTRA
SIDES = ("left", "right")
PIN = "6263a3d56b4f9e42a585bdf4f83dc3b8f30f000ba7da32e9bf2b0bd747f7f51d"
LOCK = "6b7113314a9f753b7c815304d6bacfaa439cc09ee65012f6971cccd564c93f8c"
SEED = 78
STEPS = 60
START = perf_counter()


def orders():
    result = []
    for b in range(2):
        work = list(JOBS)
        random.Random(82000+b).shuffle(work)
        result.append(work)
    return result


def reset():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def check_free(cold=False):
    gpu = int(subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                       "--format=csv,noheader,nounits"], text=True).strip())
    ram = psutil.virtual_memory().available/2**20
    need(gpu >= (1332 if cold else 512) and ram >= 3072, "resource pressure")
    need(perf_counter()-START < 1800, "process timeout")
    return [gpu, round(ram)]


def budget():
    torch.cuda.synchronize()
    check_free()
    return dict(ram_MiB=psutil.Process().memory_info().peak_wset/2**20,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                reserved_MiB=torch.cuda.max_memory_reserved()/2**20)


def backend(k):
    check_free(True)
    reset()
    gs = api.render41.load_graphdeco()
    need(torch.get_num_threads() == 1 and not torch.backends.cuda.matmul.allow_tf32, "threads")
    return k.cameras(gs)


def files(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def copy(src, dst):
    with src.open("rb") as a, dst.open("xb") as b:
        shutil.copyfileobj(a, b)
    need(sha(src) == sha(dst), "copy")


def scripts():
    paths = [CODE/name for name in ("refine82.py", "refine82_io.py", "refine82_run.py",
                                     "refine82_check.py", "stereo78.py", "stereo78_read.py",
                                     "field.py")]
    paths += [HOME/f for f in ("PLAN.md", "FREEZE.md", "synthetic.py", "synthetic.json", "metrics.py")]
    paths += [CODE.parent/"stereo_gs/render41.py", CODE.parent/"official_probe/evidence.json",
              HOME.parent/"R387/evidence.py", HOME.parent/"R384/support.json"]
    return {p.name: sha(p) for p in paths}


def camera(root):
    return api.Stereo(**load(root/"camera.json")["camera"])


def photo(folder, k, loss):
    index = HOME.parent/"R384/support.json"
    need(sha(index) == e.INDEX, "R384 index")
    rec = load(index)["inputs"]
    path = folder/"inputs.npz"
    need(not path.is_symlink() and sha(path) == rec["sha256"], "R384 inputs")
    a = e.selected(path, rec, ("gray8", "origins", "rig", "core"))
    r, origins = a["rig"], a["origins"]
    need(k == api.Stereo(2880, 432, r[2], r[3], r[4]+origins[0, 0], r[5], r[6],
                         r[4]+origins[1, 0]) and tuple(a["core"]) == (1394, 34, 1906, 418),
         "native cameras")
    return a["gray8"].astype("f4")/255.


def input_check(src):
    need(src.name == "R401" and not src.is_symlink(), "input root")
    need(sha(UP/"lock.json") == LOCK and sha(UP/"manifest.json") == PIN and
         sha(src/"manifest.json") == PIN, "R401 pins")
    for path, val in load(UP/"lock.json")["lf_sha256"].items():
        import hashlib
        need(hashlib.sha256((ROOT/path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             == val, "original code")
    doc = load(UP/"manifest.json")
    need(doc["freeze_sha256"] == LOCK and len(doc["files"]) == 64, "input list")
    for name, digest in doc["files"].items():
        path = src/name
        need(path.resolve().is_relative_to(src.resolve()) and sha(path) == digest, "input digest")
    k = camera(src)
    native = unpack(src/"native.npz")
    D = native["D"]
    loss, old = e.masks(k, D)
    need(np.array_equal(D, e.decode(native["code16"]), equal_nan=True)
         and np.array_equal(loss, native["loss"]) and np.array_equal(old, native["old"]) and
         old.sum((1, 2)).tolist() == [50836, 47823] and
         loss.sum((1, 2)).tolist() == [196608, 724608], "domains")
    original = field.read(src/"old/seed.npz")
    summary = {}
    for name in ROLES:
        state = field.read(src/name/"seed.npz")
        summary[name] = k.inspect(state)
        direct = unpack(src/name/"direct.npz")
        v = np.isfinite(direct["D"])
        ids = np.flatnonzero(v)
        old_here = np.isfinite(D.ravel()[ids])
        need(np.array_equal(ids, state["id"]) and (state["parent"] == -1).all()
             and np.array_equal(state["born"], ~old_here), "slots")
        need(all(np.array_equal(state[t][old_here], original[t]) for t in field.KEYS), "O")
        y, x = np.nonzero(v)
        target = np.column_stack((x+1184, y+34, direct["D"][v]))
        need(abs(k.chart(state["xyz"])-target).max() <= 1.e-8 and
             abs(direct["z"][v]-state["xyz"][:, 2]).max() <= 1.e-12, "geometry")
    g, p = [field.read(src/name/"seed.npz") for name in ("group", "pin")]
    need(all(np.array_equal(g[t], p[t]) for t in ("xyz", "alpha", "gray", *api.META))
         and not np.array_equal(g["scale"], p["scale"]), "pin")
    return summary


def packed(model):
    return torch.cat(model.params, dim=1).detach().cpu().numpy()


def read_pair(folder, phase):
    return [unpack(folder/(phase+"_"+name+".npz")) for name in SIDES]


def same(a, b):
    return a.keys() == b.keys() and all(x.dtype == b[t].dtype and np.array_equal(x, b[t])
                                        for t, x in a.items())


def snapshot(m, dest, phase, cams, mask):
    state, raw = m.export(), m.native()
    path = dest/(phase+".npz")
    pack(path, **state)
    pack(dest/(phase+"_params.npz"), **raw)
    loaded, pair, detail = reader.reload_pair(path, m.k, cams, mask)
    need(same(state, loaded), "serialization")
    drift = float(abs(m.k.chart(loaded["xyz"])-raw["p"]).max())
    need(drift < .002, "projection")
    detail["projection_px"] = drift
    detail["reload"] = []
    for i, (v, side) in enumerate(zip(pair, SIDES, strict=True)):
        with torch.no_grad():
            compare = reader.witness(reader.unpack(m.render(cams[i], measure=True)[0]), v)
        need(max(compare["max_gray"], compare["max_alpha"]) < 1.e-5 and
             compare["max_z_mm"] < .02 and compare["common"] > 0 and
             compare["lost"] == compare["gained"] == 0, "render roundtrip")
        detail["reload"].append(compare)
        pack(dest/(phase+"_"+side+".npz"), **v)
    return detail
