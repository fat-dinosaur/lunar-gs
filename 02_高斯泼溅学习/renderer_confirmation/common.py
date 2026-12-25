"""Shared E009 byte formats. No solver, terrain generator, label or scoring imports."""
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE/"protocol.json").read_bytes())
FACT = BASE.parent/"factorial"
FREEZE = BASE/"freeze.json"
N = CFG["n"]
STEPS = tuple(CFG["steps"])
ARMS = tuple(itertools.product(("gs", "pull"), (0, 1), (0, 1), (0, 1))) + tuple(
    ("none", 1, a, h) for a, h in itertools.product((0, 1), repeat=2))
DEFAULT = (1, 0, 1)
TILE = (2, N, N)
SHAPE = (len(ARMS), len(STEPS), N, N)
FLOAT = np.dtype("<f4")
PUBLIC = {"study", "phase", "freeze", "private_commit", "public_key", "jobs"}
RECORD = {"id", "angle", "image_sha", "order", "job_sha"}
DEV_KEY = bytes(32)  # Known test fixture, forbidden in a formal release.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def signature(obj):
    return sha(encoded(obj))


def decode(data):
    obj = json.loads(data)
    require(encoded(obj) == data, "noncanonical metadata")
    return obj


def parse(path):
    return decode(path.read_bytes())


def hex64(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def checksum(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def freeze_state():
    versions = {k: platform.python_version() if k == "python" else importlib.metadata.version(k)
                for k in CFG["versions"]}
    require(versions == CFG["versions"], "runtime mismatch")
    files = sorted(BASE.glob("*.py")) + [BASE/"protocol.json", BASE/"protocol.md",
        FACT/"solver.py", FACT/"tests.py", FACT/"experiment.py", FACT/"confirmation.md",
        BASE.parent/"fair_ablation/control.py"]
    require(checksum(FACT/"solver.py") == CFG["independent_solver_sha256_lf"], "solver drift")
    require(checksum(files[-1]) == CFG["pull_sha256_lf"], "inverse camera drift")
    return dict(study="E009", runtime=versions,
                source={p.relative_to(BASE.parent).as_posix(): checksum(p) for p in files})


def locked():
    require(json.loads(FREEZE.read_bytes()) == freeze_state(), "E009 implementation drift")
    return checksum(FREEZE)


def put(path, data):
    """Install a whole file atomically and never replace a previous complete artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, "existing artifact differs")
        return
    tmp = path.with_name(path.name+".part")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if os.name == "nt":
        os.rename(tmp, path)  # NTFS rename refuses an existing destination.
    else:
        os.link(tmp, path)
        tmp.unlink()


def approval(phase, path, action, **claims):
    if phase == "development":
        require(path is None, "development cannot consume a release")
        return
    require(phase == "formal" and path is not None, "custodian authorization required")
    require(json.loads(path.read_bytes()) == dict(study="E009", action=action, **claims),
            "wrong custodian authorization")


def separate(*paths):
    folders = [p.resolve() for p in paths]
    for a, b in itertools.combinations(folders, 2):
        require(a != b and a not in b.parents and b not in a.parents, "overlapping paths")


def phase_size(phase):
    require(phase in ("development", "formal"), "unknown phase")
    return len(CFG["development"]) if phase == "development" else CFG["formal"]["count"]


def dev_public():
    return Ed25519PrivateKey.from_private_bytes(DEV_KEY).public_key().public_bytes_raw().hex()


def order_for(code):
    # Domain-separated deterministic permutation, independent of method results.
    return sorted(range(len(ARMS)), key=lambda j: signature(["arm", code, j]))


def image_record(code, angle, image):
    data = dict(id=code, angle=angle, image_sha=sha(image), order=order_for(code))
    return data | dict(job_sha=signature(["E009-input", data]))


def load_index(folder, phase, expected):
    index = parse(folder/"index.json")
    require(set(index) == PUBLIC and index["phase"] == phase and index["study"] == "E009",
            "wrong study, phase or extra metadata")
    require(signature(index) == expected and index["freeze"] == locked(), "input release mismatch")
    require(hex64(index["private_commit"]) and hex64(index["public_key"]), "missing commitments")
    require((index["public_key"] == dev_public()) == (phase == "development"), "key mode")
    jobs = index["jobs"]
    require(len(jobs) == 24*phase_size(phase), "incomplete job list")
    codes = []
    for item in jobs:
        require(set(item) == RECORD and hex64(item["id"]) and hex64(item["image_sha"]),
                "invalid item metadata")
        require(type(item["angle"]) is int and item["angle"] in CFG["angles"], "camera mismatch")
        require(encoded(item["order"]) == encoded(order_for(item["id"])), "method order mismatch")
        core = {k: v for k, v in item.items() if k != "job_sha"}
        require(item["job_sha"] == signature(["E009-input", core]), "bad item digest")
        codes.append(item["id"])
    require(codes == sorted(set(codes)), "invalid run order")
    for a in CFG["angles"]:
        require(sum(item["angle"] == a for item in jobs) == len(jobs)//2, "angle imbalance")
    require({p.name for p in folder.iterdir()} == {"index.json", "frames"}, "unexpected public file")
    require({p.name for p in (folder/"frames").iterdir()} == {s+".bin" for s in codes},
            "unexpected or missing images")
    return index


def read_frame(folder, job):
    buf = (folder/"frames"/(job["id"]+".bin")).read_bytes()
    require(len(buf) == 4*int(np.prod(TILE)) and sha(buf) == job["image_sha"], "input changed")
    data = np.frombuffer(buf, dtype=FLOAT).reshape(TILE)
    require(np.isfinite(data).all() and data.min() >= 0 and data.max() <= 1, "invalid image")
    return data
