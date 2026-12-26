"""E018 custody only. One-time creation and deterministic full replay."""
from copy import deepcopy
import hmac
from itertools import product
import struct

import numpy as np

from psf_pairs import EPSILONS, LEVELS, SHIFTS, generate
from .public import (INDEX, directory, encode, ids, inventory, manifest, pinned,
                     read, require, sha, verify_inputs)


_VERSION = "E018/psf_batch/v1"
_DEV = bytes(range(32))
_PRIVATE = ("seed.bin", "mapping.json", "worlds.jsonl", "manifest.json")
_ARRAYS = ("y", "z", "ideal_y", "ideal_z", "dy", "dz")


def _seed(master, dev):
    require(type(master) is bytes and len(master) == 32, "expected 32-byte master")
    require((master == _DEV) == dev, "seed incompatible with mode")


def _paths(private, images, *, new=False):
    p, q = (directory(path, new=new).resolve(strict=not new) for path in (private, images))
    require(not p.is_relative_to(q) and not q.is_relative_to(p), "overlapping directories")
    return p, q


def _order(master, dev, group_count):
    mode = "dev" if dev else "formal"
    prefix = f"{_VERSION}/{mode}/{group_count}/".encode("ascii")
    ranked = []
    for g, c, m in product(range(group_count), range(72), (4, 8)):
        message = prefix + struct.pack(">BBB", g, c, m)
        ranked.append((hmac.digest(master, message, "sha256"), g, c, m))
    require(len({r[0] for r in ranked}) == len(ranked), "duplicate anonymous rank")
    return [(g, c, m) for _, g, c, m in sorted(ranked)]


def _worlds(master, group_count):
    scenes, serialized = {}, bytearray()
    expected = list(product(LEVELS, SHIFTS, EPSILONS))
    require(len(expected) == 72, "unexpected scene count")
    for g in range(group_count):
        group = generate(master, g)
        require([(r["level"], r["d"], r["eps"]) for r in group] == expected,
                "unexpected group layout")
        for c, row in enumerate(group):
            require(row["metadata"]["group"] == g, "incorrect group")
            require(all(row[k].shape == (17,) and row[k].dtype == np.float64
                        and np.isfinite(row[k]).all() for k in _ARRAYS), "invalid truth array")
            fields = {k: (v.tolist() if k in _ARRAYS else v) for k, v in row.items()}
            serialized.extend(encode(dict(group=g, case=c, **fields)))
            scenes[g, c] = row
    return scenes, bytes(serialized)


def _materialize(master, dev, group_count, *, expose=False):
    names = ids(group_count, dev)
    _seed(master, dev)
    scenes, worlds = _worlds(master, group_count)
    order = _order(master, dev, group_count)
    index, data, mapping, records = bytearray(), bytearray(), {}, {}
    for key, (g, c, m) in zip(names, order, strict=True):
        row = scenes[g, c]
        window = slice(8-m, 9+m)
        index.extend(INDEX.pack(int(key), 2*m+1))
        for name in ("y", "z"):
            data.extend(row[name][window].astype("<f8", copy=False).tobytes())
        data.extend(struct.pack("<d", row["eps"]))
        mapping[key] = dict(group=g, case=c, m=m)
        if expose:
            records[key] = dict(**mapping[key], **deepcopy(row))

    public = {"index.bin": bytes(index), "requests.bin": bytes(data),
              "manifest.json": manifest(dev, index, data)}
    hidden = {"seed.bin": master, "mapping.json": encode(mapping), "worlds.jsonl": worlds}
    hidden["manifest.json"] = encode(dict(
        version=_VERSION, dev=dev, group_count=group_count, image_pin=sha(public["manifest.json"]),
        files={k: sha(v) for k, v in hidden.items()}))
    return hidden, public, records


def _put(path, data):
    with path.open("xb") as stream:
        require(stream.write(data) == len(data), "short write")


def _match(path, expected):
    inventory(path, expected)
    for name, data in expected.items():
        require(read(path / name, len(data)) == data, "replay mismatch at " + name)


def create(master, private, images, *, dev, group_count, approved):
    ids(group_count, dev)
    require(type(approved) is bool, "expected Boolean approved")
    if not dev and not approved:
        raise PermissionError("formal creation requires approved=True")
    _seed(master, dev)
    p, q = _paths(private, images, new=True)
    hidden, public, _ = _materialize(master, dev, group_count)
    p.mkdir(mode=0o700, parents=True, exist_ok=False)
    q.mkdir(mode=0o700, parents=True, exist_ok=False)
    # An interrupted write never publishes the public manifest before both trees.
    for path, files in ((p, hidden), (q, public)):
        for name, data in files.items():
            if name != "manifest.json":
                _put(path / name, data)
    for path, files in ((p, hidden), (q, public)):
        _put(path / "manifest.json", files["manifest.json"])
    pins = sha(hidden["manifest.json"]), sha(public["manifest.json"])
    verify(p, q, *pins, dev=dev, group_count=group_count)
    return pins


def replay(private, private_pin, *, dev, group_count, expose=False):
    ids(group_count, dev)
    path = directory(private)
    inventory(path, _PRIVATE)
    pinned(path, private_pin)
    hidden, public, records = _materialize(read(path / "seed.bin", 32), dev, group_count,
                                          expose=expose)
    _match(path, hidden)
    return public, records


def verify(private, images, private_pin, image_pin, *, dev, group_count):
    p, q = _paths(private, images)
    verify_inputs(q, image_pin, dev=dev, group_count=group_count)
    public, _ = replay(p, private_pin, dev=dev, group_count=group_count)
    require(sha(public["manifest.json"]) == image_pin, "wrong cross-tree pin")
    _match(q, public)
