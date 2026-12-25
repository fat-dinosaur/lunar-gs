"""Read only named definitions from the registered Git blobs, then execute on one CPU."""
import ast
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_info

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if (torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
        or any(row["num_threads"] != 1 for row in threadpool_info())):
    raise RuntimeError("require a fresh single-thread CPU process")

HERE = Path(__file__).resolve().parent
BASE = "3af72a89980529a5624d38d516d17c945f597bcf"
FILES = [
    ("fair_ablation/control.py", "9bb4ab61702ba6ace47459ff4f833f2a1691ad02",
     ("segments", "intersect", "Pull")),
    ("factorial/solver.py", "8512416f9693ab920e7aa79313abbcc257144e72", ("camera", "Layers")),
]


def _git(*args):
    return subprocess.check_output(["git", "--no-lazy-fetch", *args], cwd=HERE)


def _load():
    env = dict(torch=torch, F=F, math=math, SimpleNamespace=SimpleNamespace)
    for path, oid, names in FILES:
        if _git("rev-parse", BASE+":02_高斯泼溅学习/"+path).decode().strip() != oid:
            raise RuntimeError("unexpected source "+path)
        tree = ast.parse(_git("cat-file", "blob", oid).decode("utf-8-sig"), filename=path)
        found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        if tuple(n.name for n in found) != names:
            raise ValueError("wrong component")
        if path.endswith("solver.py"):
            const, = [n for n in tree.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Tuple)
                      and [v.id for v in n.targets[0].elts] == ["GSD", "NOISE", "MAXIMUM"]]
            found.insert(0, const)
        exec(compile(ast.Module(body=found, type_ignores=[]), path, "exec"), env)
    return SimpleNamespace(**{k: v for k, v in env.items() if not k.startswith("_")})


src = _load()


def camera(h=17, w=65, angle=20., dtype=torch.float64):
    if dtype == torch.float32:
        return src.camera(h, w, angle)
    return src.Pull(h, w, (-angle, angle), SimpleNamespace(detector_sigma_px=.65, sigma_xy_px=.5),
                    src.MAXIMUM, dtype=dtype)
