"""Lossless prediction identities. Never use a ZIP timestamp as an array identity."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = ROOT/"06_实验与结果"
BASE = ROOT/"local/external/E007"


def load(p):
    return json.loads(Path(p).read_text("utf-8"))


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       indent=2)+"\n").encode("utf-8")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_hash(array):
    a = np.ascontiguousarray(array)
    if a.dtype.hasobject:
        raise ValueError("unsafe cache")
    m = hashlib.sha256(encoded([a.dtype.str, list(a.shape)]))
    m.update(a.tobytes(order="C"))
    return m.hexdigest()


def array_ids(record):
    return {k: array_hash(v) for k, v in sorted(record.items())}


def csv_bytes(rows):
    if not rows:
        raise ValueError("cannot sign an empty table")
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        if row.keys() != rows[0].keys():
            raise ValueError("columns")
        w.writerow({k: format(v, ".17g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()})
    return f.getvalue().encode("utf8")


def save(path, payload):
    """Write once. A replay may assert equality, never replace a signed payload."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"different payload: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f".{os.getpid()}.part")
    with temp.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    # Link is an atomic no-overwrite publication on NTFS and standard Unix filesystems.
    os.link(temp, path)
    temp.unlink()


def read_case(where, key, signature):
    p = Path(where)/key
    receipt = load(p/"receipt.json")
    if receipt["key"] != key or receipt["signature"] != signature:
        raise ValueError("wrong prediction identity")
    with np.load(p/"maps.npz", allow_pickle=False) as f:
        maps = {k: f[k] for k in f.files}
    if array_ids(maps) != receipt["maps"]:
        raise ValueError("prediction arrays changed")
    if bool(receipt["result"]["status"] == "ok") != bool(maps):
        raise ValueError("wrong failure mask")
    return receipt, maps


def store_case(where, key, signature, result, maps):
    p = Path(where)/key
    receipt = {"key": key, "signature": signature, "maps": array_ids(maps), "result": result}
    file = p/"maps.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as prev:
            if array_ids(prev) != receipt["maps"]:
                raise ValueError("inconsistent cache")
    else:
        f = io.BytesIO()
        np.savez(f, **maps)
        save(file, f.getvalue())
    save(p/"receipt.json", encoded(receipt))
    return receipt
