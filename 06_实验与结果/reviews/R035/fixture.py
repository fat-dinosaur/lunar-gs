"""Isolated allow-list for the frozen target. No worktree imports or author IO."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "acb4a8577f20a9441330d7b7d8f16dbcfbdfaae3"
TARGETS = {"guarded_gs":"inverse", "certified_patch":"scan", "relief_update":"relief_update"}
DIGESTS = {}


def load_target(package, module):
    assert package in TARGETS and module in ("__init__",TARGETS[package])
    key = package if module == "__init__" else package+"."+module
    path = REV+":05_算法代码/"+package+"/"+module+".py"
    raw = subprocess.check_output(["git","show",path], cwd=HERE.parents[2])
    DIGESTS[key] = sha256(raw).hexdigest()
    if key not in sys.modules:
        sys.modules[key] = ModuleType(key)
    mod = sys.modules[key]
    mod.__package__, mod.__file__ = package,path
    exec(compile(raw,path,"exec"),mod.__dict__)
    setattr(sys.modules[package],module,mod)
    return mod


def bind(solver=False):
    if not __debug__:
        raise RuntimeError("assertions required")
    for p in TARGETS:
        assert p not in sys.modules
        sys.modules[p] = ModuleType(p)
        sys.modules[p].__path__ = []
    load_target("certified_patch","scan")
    base = load_target("certified_patch","__init__")
    inverse = load_target("guarded_gs","inverse")
    if not solver:
        return inverse,base
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    load_target("relief_update","relief_update")
    relief = load_target("relief_update","__init__")
    return inverse,base,load_target("guarded_gs","__init__"),relief


def save(name, obj):
    if not __debug__:
        raise RuntimeError("assertions required")
    payload = (json.dumps(dict(source=REV, hashes=DIGESTS, result=obj),ensure_ascii=False,
                          sort_keys=True,indent=2,default=str)+"\n").encode()
    path = HERE/(name+".json")
    if sys.argv[1:] == ["--create"]:
        with path.open("xb") as handle:
            handle.write(payload)
    else:
        assert not sys.argv[1:] and path.read_bytes() == payload, name
    print("PASS",name,len(payload),flush=True)
