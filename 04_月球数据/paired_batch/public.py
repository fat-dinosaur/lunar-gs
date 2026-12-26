"""Canonical NPZ and public E016 verification. No custody or terrain dependency."""
import hashlib
import io
import json
from pathlib import Path
import re
import stat
from zipfile import BadZipFile, ZIP_STORED, ZipFile, ZipInfo

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ids(dev):
    require(type(dev) is bool, "expected Boolean dev")
    return [f"{i:04d}" for i in range(1, (32 if dev else 512) + 1)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("ascii")


def _plain(info):
    return (not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def directory(path, *, new=False):
    """Require a distinct plain directory, disallowing symlink and junction ancestors."""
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


def read(path, limit):
    info = path.lstat()
    require(_plain(info) and stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
            "expected plain single-link file")
    require(info.st_size <= limit, "oversized file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) == info.st_size, "size changed while reading")
    return data


def pinned(path, pin):
    require(type(pin) is str and re.fullmatch(r"[0-9a-f]{64}", pin), "invalid SHA-256 pin")
    data = read(path / "manifest.json", 128 * 1024)
    require(sha(data) == pin, "manifest pin mismatch")
    return data


def _npy(array):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, array, version=(1, 0), allow_pickle=False)
    return buf.getvalue()


def archive(**arrays):
    """NPY v1.0, little endian, fixed ZIP metadata, no compression or timestamps from disk."""
    buf = io.BytesIO()
    with ZipFile(buf, mode="w", compression=ZIP_STORED, allowZip64=False) as z:
        for name, a in sorted(arrays.items()):
            require(type(a) is np.ndarray and not a.dtype.hasobject, "unsafe array")
            info = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            info.compress_type = ZIP_STORED
            z.writestr(info, _npy(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))))
    return buf.getvalue()


# Read against exact headers and fixed byte budgets before interpreting any payload.
_SCHEMA = {"codes": np.zeros((2, 33, 33), "<i4"), "initial_m": np.zeros((33, 33), "<f8")}
_HEADERS = {k: _npy(v)[:-v.nbytes] for k, v in _SCHEMA.items()}
_SIZE = len(archive(**_SCHEMA))


def _validate_npz(blob):
    require(len(blob) == _SIZE, "noncanonical NPZ size")
    arrays = {}
    with ZipFile(io.BytesIO(blob), "r") as z:
        require(z.namelist() == [k + ".npy" for k in _SCHEMA], "unexpected NPZ members")
        for k, template in _SCHEMA.items():
            info = z.getinfo(k + ".npy")
            header = _HEADERS[k]
            require(info.compress_type == ZIP_STORED
                    and info.file_size == info.compress_size == len(header) + template.nbytes,
                    "noncanonical ZIP member")
            raw = z.read(info)
            require(raw.startswith(header), "unexpected NPY header")
            arrays[k] = np.frombuffer(raw, template.dtype, offset=len(header)).reshape(template.shape)
    require(archive(**arrays) == blob, "noncanonical archive bytes")
    c, z = arrays["codes"], arrays["initial_m"]
    require(c.min() >= 0 and c.max() <= 4096, "invalid codes")
    require(np.isfinite(z).all() and abs(z).max() <= 4 and (64*z == np.rint(64*z)).all()
            and abs(np.diff(z, axis=1)).max() <= 0.25, "invalid initial heights")


def verify_inputs(images: Path, image_pin: str, *, dev: bool) -> list[str]:
    """Return sorted anonymous stems only. Recompute the exact public manifest."""
    names = ids(dev)
    images = directory(images)
    inventory(images, ["manifest.json", *(key + ".npz" for key in names)])
    manifest = pinned(images, image_pin)
    hashes = {}
    for key in names:
        data = read(images / (key + ".npz"), _SIZE)
        try:
            _validate_npz(data)
        except BadZipFile as exc:
            raise ValueError('corrupt input archive') from exc
        hashes[key] = sha(data)
    require(encode(hashes) == manifest, "public digest list mismatch")
    return names
