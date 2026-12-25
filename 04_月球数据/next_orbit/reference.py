"""Read only named, pinned project definitions. No E007/E008 data loaders."""
import ast
import csv
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT/"local/next_orbit"
PLAN = json.loads((HERE/"plan.json").read_text(encoding="utf8"))
PIDS = tuple(PLAN["products"])
R, FRAME = PLAN["radius_m"], PLAN["reference_frame"]
CENTER = tuple(PLAN["catalogue"])
BLOBS = {
    "wide": ("05_算法代码/wide_stereo/geometry.py", "0bcddb87dda2b0fc3381a10dc390c35a474110c2"),
    "right": ("04_月球数据/lunokhod_orbit/runtime.py", "f5d2877c815f0711161fd0e1401ee853951f13ef"),
    "audit": ("04_月球数据/lunokhod_orbit/audit.py", "168823c1e3bc7ea49bad0f0c732be860f4bf978d"),
    "kernels": ("04_月球数据/lunokhod_orbit/inputs.csv", "14de3186feebbed460b1747a891b9839302293bf"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


@lru_cache(maxsize=None)
def pinned(key):
    path, sha = BLOBS[key]
    expected = PLAN["code_reference"]+":"+path
    check(git("rev-parse", expected).decode().strip() == sha, "unreviewed reference "+path)
    return git("cat-file", "blob", sha).decode("utf-8-sig")


def definitions(key, names, **bindings):
    path = BLOBS[key][0]
    tree = ast.parse(pinned(key), filename=path)
    chosen = set(names.split())
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in chosen]
    check({node.name for node in tree.body} == chosen, "unexpected API "+path)
    ns = dict(globals(), **bindings)
    exec(compile(tree, path, "exec"), ns)
    return SimpleNamespace(**{name: ns[name] for name in chosen})
