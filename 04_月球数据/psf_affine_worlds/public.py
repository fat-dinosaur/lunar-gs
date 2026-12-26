"""Public binary validator. Never import custody, scene definitions or affine settings."""
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from psf_batch.public import (INDEX, _Inputs, directory, encode, inventory, pinned,
                              read, require, sha)

VERSION = "E021/psf_affine_worlds/v1"
FORMAL = (16, 32, 64)
WIDTHS = (9, 17)
ERRORS = (2**-28, 2**-10)


def ids(group_count, dev):
    require(type(dev) is bool and type(group_count) is int, "expected Boolean dev and integer count")
    require(1 <= group_count <= 4 if dev else group_count in FORMAL, "unsupported E021 group count")
    return [f"{i:05d}" for i in range(1, 432*group_count+1)]


def manifest(dev, index, data):
    return encode({"version": VERSION, "dev": dev, "index.bin": sha(index), "requests.bin": sha(data)})


def open_inputs(images: Path, image_pin: str, *, group_count: int,
                dev: bool | None = None) -> Mapping:
    """A dispatcher alone opens this snapshot. Pass each solver only one copy of (y,z,eps)."""
    if dev is None:  # Disjoint batch sizes.
        dev = type(group_count) is int and group_count <= 4
    names = ids(group_count, dev)
    path = directory(images)
    inventory(path, ("manifest.json", "requests.bin", "index.bin"))
    body = pinned(path, image_pin)
    index = read(path/"index.bin", len(names)*INDEX.size)
    data = read(path/"requests.bin", group_count*216*(19+35)*8)
    require(body == manifest(dev, index, data), "wrong public manifest or mode")
    offset, rows, counts = 0, {}, Counter()
    for key, (number, n) in zip(names, INDEX.iter_unpack(index), strict=True):
        require(number == int(key) and n in WIDTHS, "incorrect anonymous index")
        stop = offset + (2*n+1)*8
        require(stop <= len(data), "truncated request")
        blob = data[offset:stop]
        values = np.frombuffer(blob, dtype="<f8")
        y, z, eps = values[:n], values[n:-1], float(values[-1])
        require(eps in ERRORS and np.isfinite(values).all(), "invalid data")
        require(np.all((y > 0) & (y < 1)) and
                np.all((z >= -1/8-eps) & (z <= 11/8+eps)), "impossible affine observations")
        grid = values[:-1]*2**48
        require(np.array_equal(grid, np.rint(grid)), "off-grid observations")
        counts[n, eps] += 1
        rows[key] = blob
        offset = stop
    require(offset == len(data), "trailing request")
    require(all(counts[n, eps] == 108*group_count for n in WIDTHS for eps in ERRORS),
            "window or error budget imbalance")
    return _Inputs(rows)


def verify_inputs(images: Path, image_pin: str, *, group_count: int,
                  dev: bool | None = None) -> list[str]:
    return list(open_inputs(images, image_pin, group_count=group_count, dev=dev))
