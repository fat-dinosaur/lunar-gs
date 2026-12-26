"""E011 immutable byte contract. Observer-side code never needs the hidden seed."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALG = ROOT/"05_算法代码"
sys.path.insert(0, str(ALG))
EXPERIMENT = "E011"
N, GROUPS, COUNT = 33, 64, 512
OUTPUTS = ("proposal", "half", "loose", "single", "guard", "lower", "upper")
LOCK = HERE/"freeze.json"
PROOFS = ("guarded_gs/__init__.py", "guarded_gs/inverse.py",
          "certified_patch/__init__.py", "certified_patch/scan.py",
          "relief_update/__init__.py", "relief_update/relief_update.py")
INPUT_SIZE = 16*N*N
OUTPUT_SIZE = 8*len(OUTPUTS)*N*N


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def pin(x):
    require(type(x) is str and re.fullmatch("[0-9a-f]{64}", x), "expected SHA256")
    return x


def encode(x):
    return (json.dumps(x, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)+"\n").encode()


def checked(p, h, size=None):
    require(p.is_file() and not p.is_symlink() and (size is None or p.stat().st_size == size),
            "missing, linked or wrong size")
    raw = p.read_bytes()
    require(sha(raw) == pin(h), "changed file "+p.name)
    return raw


def json_at(p, h):
    data = checked(p, h)
    d = json.loads(data)
    require(encode(d) == data, "noncanonical JSON")
    return d


def write_once(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    checked(p, sha(b))
    return sha(b)


def resume(p, b):
    if p.exists():
        checked(p, sha(b), len(b))
        return sha(b)
    return write_once(p, b)


def sources():
    selected = [ALG/p for p in PROOFS] + [HERE/p for p in (
        "contract11.py","generate11.py","predict11.py","score11.py","test11.py")]
    selected.extend([ROOT/"06_实验与结果/protocols/E011_实施.md",
                     ALG/"guarded_gs/protocol.md", ALG/"guarded_gs/proof.md",
                     ALG/"certified_patch/proof.md"])
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes().replace(b"\r\n", b"\n")) for p in selected}


def code():
    frozen = encode(sources())
    require(LOCK.read_bytes() == frozen, "E011 freeze changed")
    return sha(frozen)


def published(rev, files):
    """Require a locally available commit already in the published main ancestry."""
    require(type(rev) is str and re.fullmatch("[a-f0-9]{40}", rev), "published commit")
    def git(*args):
        return subprocess.check_output(["git","-C",str(ROOT),"--no-replace-objects",*args])
    remote = git("ls-remote","origin","refs/heads/main").decode().split()
    require(len(remote)==2 and remote[1]=="refs/heads/main","remote")
    git("merge-base","--is-ancestor",rev,remote[0])
    for p in (LOCK,*files):
        require(git("show",rev+":"+p.relative_to(ROOT).as_posix())==p.read_bytes(),"published file")
    for name,h in sources().items():
        require(sha(git("show",rev+":"+name).replace(b"\r\n",b"\n"))==h,"published implementation")


def pack_input(c, z):
    require(c.dtype == np.int32 and c.shape == (2,N,N) and c.min() >= 0 and c.max() <= 4096, "codes")
    require(z.dtype == np.float64 and z.shape == (N,N) and np.all(np.abs(z)<=4)
            and np.array_equal(z*64, np.rint(z*64)), "initial grid")
    return c.astype("<i4").tobytes() + z.astype("<f8").tobytes()


def unpack_input(raw):
    require(len(raw) == INPUT_SIZE, "input length")
    c = np.frombuffer(raw, "<i4", count=2*N*N).reshape(2,N,N).copy()
    z = np.frombuffer(raw, "<f8", offset=8*N*N).reshape(N,N).copy()
    require(pack_input(c,z)==raw, "input round trip")
    return c,z


def pack_output(d):
    require(set(d)==set(OUTPUTS), "methods")
    for m in OUTPUTS:
        a = d[m]
        require(a.dtype == np.float64 and a.shape==(N,N) and np.isfinite(a).all(), m)
    return b"".join(d[m].astype("<f8").tobytes() for m in OUTPUTS)


def unpack_output(raw):
    require(len(raw) == OUTPUT_SIZE, "output length")
    cube = np.frombuffer(raw, "<f8").reshape(len(OUTPUTS),N,N)
    result = dict(zip(OUTPUTS, cube, strict=True))
    require(pack_output(result) == raw, "output round trip")
    return result


def roster(data, n):
    require(type(data) is dict and len(data)==n, "roster")
    for k, v in data.items():
        require(re.fullmatch("[0-9a-f]{32}", k), "anonymous ID")
        pin(v)
    return sorted(data)


def inventory(folder, ids, ext):
    require(folder.is_dir() and not folder.is_symlink() and not folder.is_junction()
            and sorted(p.name for p in folder.iterdir()) == [k+ext for k in ids], "inventory")


def inputs(base, h, trial="formal"):
    obj = json_at(base/"input.json", h)
    require(set(obj) == {"id","phase","code","seed_commitment","inputs","constructed_nonempty"} and
            obj["id"] == EXPERIMENT and obj["phase"] == trial and obj["code"] == code()
            and obj["constructed_nonempty"] is True, "input contract")
    pin(obj["seed_commitment"])
    ids = roster(obj["inputs"], COUNT if trial=="formal" else 8)
    inventory(base/"inbox", ids, ".bin")
    return obj, ids
