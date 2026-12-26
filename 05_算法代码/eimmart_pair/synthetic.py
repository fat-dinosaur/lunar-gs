"""CPU-only fixtures for tests in the development tree. Never used by solve_pair."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .bindings import PIDS, R, Strip
from .solver import Identity, Solver

# Only the analytical camera class and fake context are reused. The rendering
# below is new. Neither solver calls any production runtime or reads any pixels.
_PATH = Path(__file__).resolve().parents[1]/"jackson_pair"/"synthetic.py"
if sha256(_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != (
        "9073e99cf170a713a78ff7c46a81f920adadd87b804fa3d7c632e14c779cb411"):
    raise ImportError("fixture changed")
from jackson_pair import synthetic as old
if Path(old.__file__).resolve() != _PATH:
    raise ImportError("shadow fixture")

SEED, HEIGHT, BIAS = 200501, 54., -4.5
FAKE = Identity((.001, .001), (("-85", "origin"), ("-85000", ("bus0", "bus1")),
                               ("-85610", "head")), 3)


class Runtime(old.Runtime):
    PIDS = PIDS

    @staticmethod
    def build(geometry, cams, lon, lat, half=245):
        grid = geometry.Grid(lon, lat)
        return tuple(geometry.Lines(grid, cams[p], half=half) for p in PIDS)


def cameras(reference=False):
    if reference:
        cams = old.Cameras()
    else:
        cams = old.Cameras()
        cams.clear()
        cams.coverage = {}
        for i, pid in enumerate(PIDS):
            cam = old.Camera(i)
            cam.pid = pid
            cams[pid] = cam
            cams.coverage[pid] = {key: dict(file=name[i] if isinstance(name, tuple) else name,
                                           margin_s=1.) for key, name in FAKE.files}
    for c in cams.values():
        # Negative speed in the camera X direction, no array or detector flips.
        c.speed = -1.25
    return cams


def setup(reference=False):
    solver = old.Solver(old.Runtime, old.SYNTHETIC) if reference else Solver(Runtime, FAKE)
    return solver, cameras(reference)


def strips(cams, height=HEIGHT, bias=BIAS, empty=False):
    """Parallel straight tracks over a new noisy Lambertian plane X=R+height."""
    if not empty:
        noise = np.random.default_rng(SEED).standard_normal((520, 5600), dtype=np.float32)
        texture = .42+.32*gaussian_filter(noise, 1.25)+.52*gaussian_filter(noise, 3.5)
    pair = []
    for i, cam in enumerate(cams.values()):
        top = cam.base-200
        frame = np.full((400, cam.ns), np.nan, np.float32)
        if not empty:
            dirs = cam.direction(np.arange(cam.ns))
            t = (R+height-cam.center[0])/dirs[:, 0]
            east = cam.center[1]+t*dirs[:, 1]
            for first in range(0, 400, 20):
                rows = top+np.arange(first, first+20)-i*bias
                south = (rows-cam.base)[:, None]*cam.speed-t*dirs[:, 2]
                uv = np.broadcast_arrays(260+south/1.5, 2800+east/1.5)
                frame[first:first+20] = map_coordinates(texture, uv, order=1, cval=np.nan)
        pair.append(Strip(frame, top))
    return tuple(pair)
