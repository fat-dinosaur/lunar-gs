"""Zero-based camera integration. No import of a real camera, kernel or data cache."""
from typing import NamedTuple

import numpy as np

from .reader import Block
from .spec import CAMERA, LINES, SAMPLES, require, scene


class Sample(NamedTuple):
    signal: np.ndarray
    valid: np.ndarray


def check_camera(camera, pid):
    """Check observable attributes of a project NAC or repeat_projection.Camera."""
    spec = scene(pid)
    require(camera.pid == pid and camera.nl == LINES and tuple(camera.span) == CAMERA,
            "wrong product, line count or camera bounds")
    require((camera.pitch, camera.f, camera.k, camera.bore) ==
            (-.007, 701.57, 1.83e-5, 2496.), "wrong NAC-R optics")
    if hasattr(camera, "site"):
        require(camera.site == "primary", "wrong projection site")
        raw = camera._exact
        if raw is None:
            # A detached batch camera exposes neither the clock nor the kernel pool.
            return "batch-detached"
        require(raw is not camera and not hasattr(raw, "site"), "unrecognised raw camera")
        check_camera(raw, pid)
        return "batch-with-raw"
    require((camera.id, camera.frame, camera.ns) == (-85610, "LRO_LROCNACR", SAMPLES),
            "wrong detector")
    require(abs(camera.period-spec.period) <= 1.e-15 and
            camera.et0 == camera.preroll + 1024.5 * camera.period and
            np.isfinite(camera.et0), "line-clock convention")
    return "raw"


def interpolate(block, sample, line, *, valid):
    """Native sample/line -> I/F. Only strictly positive bilinear contributors count.

    valid must be the projection's boolean mask, or an explicit boolean mask for
    known native positions. Never normalise away a missing or out-of-block pixel.
    """
    require(isinstance(block, Block), "expected a decoded primary A block")
    require(np.asarray(valid).dtype == np.bool_, "geometric mask must be boolean")
    u, v, ok = np.broadcast_arrays(np.asarray(sample, dtype=float),
                                   np.asarray(line, dtype=float), valid)
    h, w = block.window.shape
    x, y = u-block.window.sample0, v-block.window.line0
    inside = ok & (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    # Substitute zero only for safe array indexing. These outputs remain invalid.
    x, y = np.where(inside, x, 0.), np.where(inside, y, 0.)
    i, j = x.astype(np.intp), y.astype(np.intp)
    dx, dy = x-i, y-j
    good = np.array(inside, copy=True)
    out = np.zeros(u.shape, dtype=np.float64)
    for row, wy in ((j, 1.-dy), (np.minimum(j+1, h-1), dy)):
        for col, wx in ((i, 1.-dx), (np.minimum(i+1, w-1), dx)):
            active = (wx > 0) & (wy > 0)
            good &= ~active | block.valid[row, col]
            out += np.where(active, block.signal[row, col], 0.) * wx * wy
    return Sample(np.where(good, out, np.nan), good)


def project_if(block, camera, east, north, height=0., *, min_margin=0.):
    """Sample a matching repeat_projection.Camera. Retain original projection and mask."""
    mode = check_camera(camera, block.pid)
    require(mode != "raw", "project_if needs the batch projection interface")
    hit = camera.project(east, north, height, min_margin=min_margin)
    return hit, interpolate(block, hit.sample, hit.line, valid=hit.valid)
