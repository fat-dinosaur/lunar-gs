"""Public-only E018 input validation and read-only anonymous dispatch."""
from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
from struct import Struct

import numpy as np


INDEX = Struct("<HB")  # anonymous number, vector length
_WIDTHS = (9, 17)
_EPS = (2**-28, 2**-10)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, ensure_ascii=True,
                       separators=(",", ":")) + "\n").encode("ascii")


def ids(group_count, dev):
    require(type(dev) is bool, "expected Boolean dev")
    require(type(group_count) is int and 1 <= group_count <= (4 if dev else 64),
            "expected 1..4 development or 1..64 formal groups")
    return [f"{i:04d}" for i in range(1, 144 * group_count + 1)]


def _plain(info):
    return (not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def directory(path, *, new=False):
    if not isinstance(path, Path):
        raise TypeError("expected pathlib.Path")
    require(".." not in path.parts, "use a normalized path")
    path = path.absolute()
    for node in (*reversed(path.parents), path):
        try:
            info = node.lstat()
        except FileNotFoundError:
            if new:
                break
            raise
        if node == path and new:
            raise FileExistsError(path)
        require(_plain(info) and stat.S_ISDIR(info.st_mode), "expected plain directory")
    return path


def inventory(path, expected):
    require({p.name for p in path.iterdir()} == set(expected), "unexpected file inventory")


def read(path, size):
    info = path.lstat()
    require(_plain(info) and stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
            "expected plain single-link file")
    require(info.st_size == size, "unexpected byte count")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    require(len(data) == size, "size changed during read")
    return data


def pinned(path, pin):
    require(type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin), "invalid SHA-256 pin")
    file = path / "manifest.json"
    size = file.lstat().st_size
    require(0 < size <= 1024, "invalid manifest length")
    blob = read(file, size)
    require(sha(blob) == pin, "manifest pin mismatch")
    return blob


def manifest(dev, index, data):
    return encode({"dev": dev, "index.bin": sha(index), "requests.bin": sha(data)})


class _Inputs(Mapping):
    """Verified snapshot. Only the dispatcher holds this object."""

    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, key):
        row = np.frombuffer(self._rows[key], dtype="<f8")
        n = len(row) // 2
        return (row[:n].astype(np.float64, copy=True),
                row[n:2*n].astype(np.float64, copy=True), float(row[-1]))


def open_inputs(images: Path, image_pin: str, *, group_count: int,
                dev: bool | None = None) -> Mapping:
    """Validate a pinned batch before dispatch. Each lookup returns only y, z, eps."""
    names = ids(group_count, False if dev is None else dev)
    path = directory(images)
    inventory(path, ["index.bin", "requests.bin", "manifest.json"])
    body = pinned(path, image_pin)
    index = read(path / "index.bin", len(names) * INDEX.size)
    # Exactly 72 short and 72 long windows per group, each with a scalar eps.
    data = read(path / "requests.bin", group_count * 72 * (19 + 35) * 8)
    modes = (dev,) if dev is not None else ((False, True) if group_count <= 4 else (False,))
    require(any(body == manifest(mode, index, data) for mode in modes),
            "unexpected mode or public contents")

    offset, rows, counts = 0, {}, Counter()
    for key, (number, n) in zip(names, INDEX.iter_unpack(index), strict=True):
        require(number == int(key) and n in _WIDTHS, "missing, duplicate or malformed index")
        stop = offset + (2*n+1) * 8
        require(stop <= len(data), "short request")
        blob = data[offset:stop]
        values = np.frombuffer(blob, dtype="<f8")
        obs, eps = values[:-1], float(values[-1])
        require(eps in _EPS and np.isfinite(obs).all() and np.all((0 < obs) & (obs < 1)),
                "nonphysical observation or invalid error bound")
        require(np.array_equal(obs * 2**48, np.rint(obs * 2**48)), "unexpected precision")
        rows[key] = blob
        counts[n, eps] += 1
        offset = stop
    require(offset == len(data), "trailing request data")
    require(all(counts[n, e] == 36*group_count for n in _WIDTHS for e in _EPS),
            "window or error-budget imbalance")
    return _Inputs(rows)


def verify_inputs(images: Path, image_pin: str, *, group_count: int,
                  dev: bool | None = None) -> list[str]:
    """Verify both input tables and return only the canonical anonymous IDs."""
    return list(open_inputs(images, image_pin, dev=dev, group_count=group_count))
