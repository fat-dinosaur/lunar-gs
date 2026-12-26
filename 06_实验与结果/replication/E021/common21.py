"""E021 public, canonical bytes and record schema. Standard library only."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys

METHODS = ("a_inflated", "a_pair", "a_shared", "b_inflated", "b_main", "joint")
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_THREAD_LIMIT",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
NFORMAL = 32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def isolated():
    require(sys.flags.isolated and sys.dont_write_bytecode, "run python -I -B")
    for key in THREADS:
        os.environ[key] = "1"


def environment():
    import platform
    import numpy
    import scipy
    import threadpoolctl
    return dict(os=platform.system(), arch=platform.machine(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, threadpoolctl=threadpoolctl.__version__)


def population(dev, groups):
    require(type(dev) is bool and type(groups) is int and
            (1 <= groups <= 4 if dev else groups == NFORMAL), "wrong E021 population")
    return 432*groups


def encode(obj):
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":"))+"\n").encode("ascii")


def sha(data):
    return sha256(data).hexdigest()


def pin(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "bad SHA-256")
    return value


def obj(data):
    value = json.loads(data)
    require(type(value) is dict and encode(value) == data, "noncanonical JSON")
    return value


def plain(path, *, folder=False):
    info = path.lstat()
    valid = stat.S_ISDIR(info.st_mode) if folder else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    require(valid and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            "non-plain path "+str(path))
    return info.st_size


def tree(path):
    path = Path(path).absolute()
    require(".." not in path.parts, "normalize path")
    for part in (*reversed(path.parents), path):
        plain(part, folder=True)
    return path


def read(path, limit=16*1024**2):
    size = plain(path)
    require(size <= limit, "oversized "+path.name)
    with path.open("rb") as f:
        data = f.read(size+1)
    require(len(data) == size, "inconsistent read")
    return data


def put(path, data):
    """New output, byte-identical replay, or resume a strictly matching partial."""
    path = Path(path).absolute()
    require(type(data) is bytes and ".." not in path.parts, "invalid write")
    for p in reversed(path.parents):
        if not p.exists():
            p.mkdir(exist_ok=True)
        plain(p, folder=True)
    partial = path.with_name(path.name+".part")
    if path.exists():
        require(not partial.exists() and read(path, len(data)) == data, "different replay "+path.name)
        return
    exists = partial.exists()
    prefix = read(partial, len(data)) if exists else b""
    require(data.startswith(prefix), "different partial "+path.name)
    with partial.open("ab" if exists else "xb") as f:
        suffix = data[len(prefix):]
        require(f.write(suffix) == len(suffix), "short write")
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists() and read(partial, len(data)) == data, "write conflict")
    partial.rename(path)


def packed(y, z, eps):
    n = len(y)
    require(n == len(z) and n in (9,17), "unexpected window")
    return struct.pack(f"<{2*n+1}d", *y, *z, eps)


def fingerprint(y, z, eps):
    return sha(packed(y, z, eps))


def joint(a, b):
    result = [max(a[0], b[0]), min(a[1], b[1])]
    require(result[0] <= result[1], "empty certified intersection")
    return result


def intervals(record):
    v = record["v"]
    b = v["dual"]
    return dict(zip(METHODS, (v["a_inflated"], v["a_pair"], v["a_shared"],
                              b["inflated"], b["interval"], v["joint"]), strict=True))


def check(raw):
    r = obj(raw)
    require(set(r) == {"input_sha256","v"}, "record fields")
    pin(r["input_sha256"])
    v = r["v"]
    require(type(v) is dict and set(v)=={*METHODS[:3],"dual","joint"}, "method fields")
    b = v["dual"]
    require(type(b) is dict and b.get("mode")=="affine" and
            set(b)=={"version","mode","status","interval","inflated","gain","cuts"}, "B fields")
    for hull in intervals(r).values():
        require(type(hull) is list and len(hull)==2
                and all(type(x) in (int,float) and math.isfinite(x) for x in hull)
                and -.5 <= hull[0] <= hull[1] <= .5, "invalid hull")
    require(v["joint"] == joint(v["a_shared"], b["interval"]), "intersection mismatch")
    return r
