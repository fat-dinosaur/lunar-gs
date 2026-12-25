"""Fixed analytical development scenes. No sample IDs, files or random seeds."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from identifiability import solver
from identifiability.metrics import Region, array_digest, initial, rms
from identifiability.solver import require, checksum

require(solver.BASE == ROOT, "only use checked-out dependencies")
source = ROOT / solver.LOCK["generator"]
require(checksum(source.read_bytes()) == solver.LOCK["generator_sha256_lf"], "physical source changed")
spec = importlib.util.spec_from_file_location("_phase_response_optics", source)
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

N, PITCH = 49, 1.5
REGION = Region(N, PITCH)
D = REGION.center
require(D.sum() == 197, "disk changed")
ANGLES = (0, 31)
WAVES = range(1, 9)
CASES = ("base", "balanced", "offset", "lit", "mixed", "null")
INITIAL = {"zero": np.zeros((N, N)), "positive": np.full((N, N), .3),
           "negative": np.full((N, N), -.3), "plus": initial(N, PITCH, "plus"),
           "minus": initial(N, PITCH, "minus")}
OPPOSITE = dict(zip(INITIAL, ("zero", "negative", "positive", "minus", "plus"), strict=True))
METHODS = ("gs", "normalized", "inverse")
PHASES = {"early": .125, "late": .875, "integer": 1.5}
FORWARD = METHODS[:2]
STEPS = (1, 10, 40, 80, 160, 319, 320)
axis = (np.arange(N)-N//2)*PITCH
H = -2.*physical.shape(axis[None, :], axis[:, None])[0]
BIAS = {"balanced": -float(H[D].mean()), "offset": .4}
sensor = physical.Sensor(N, 4, .55)
nodes, weights = sensor.rule()


def slopes(angle):
    theta = math.radians(angle)
    tilt = math.tan(math.radians(20))
    return np.array([+tilt, -tilt])[:, None]*[math.cos(theta), math.sin(theta)]


def camera_images(j, angle, case, sign, *, plane=False):
    """Render two views. The signed base height is part of the physical scene."""
    require(j in WAVES and angle in ANGLES and case in CASES, "off-design scene")
    require(sign in (-1, 1), "invalid sign")
    phase = 2.*np.pi*np.modf(j*np.sqrt([2., 3., 5., 7.]))[0]
    theta = math.radians(angle)
    c, d = math.cos(theta), math.sin(theta)
    x, y = PITCH*nodes[None, :], PITCH*nodes[:, None]
    s0, t0 = c*x+d*y, -d*x+c*y
    depth = 0. if plane else -2.*sign
    bias = sign*BIAS.get(case, 0.) if not plane or case == "offset" else 0.
    light = .7 if case == "lit" else 0.
    images, worst = [], 0.
    for a in (math.tan(math.radians(20)), -math.tan(math.radians(20))):
        # h = bias + h1. The original intersection routine solves for h1.
        hit = physical.intersect(s0-a*bias, t0, a, 0., depth)
        s, t, h, *extra = hit
        error = np.max(np.abs(h+bias-bias-depth*physical.shape(s0-a*(h+bias), t0)[0]))
        worst = max(worst, float(error), hit[-1])
        signal, _ = physical.radiance((s, t, h+bias, *extra), a, 0., phase,
                                      float(case != "null"), depth, light, False)
        if case == "mixed":
            signal -= physical.reflectance(s, t, phase, 0.)[0]-.17
        images.append(sensor.integrate(signal, weights))
    require(worst <= 1.e-11, "failed ray intersection")
    return np.stack(images), worst


def scenes(j, angle, case):
    result = {}
    worst = 0.
    for side, sign in (("pit", -1), ("hill", 1), ("flat", -1), ("flat_high", 1)):
        if case != "offset" and side == "flat_high":
            continue
        result[side], error = camera_images(j, angle, case, sign, plane=side.startswith("flat"))
        worst = max(worst, error)
    diff = result["hill"]-result["pit"][::-1]
    if case != "lit":
        require(not diff.any(), "mirror identity broken")
    else:
        require(rms(diff) > 0., "expected asymmetric light")
    if case == "offset":
        require(np.array_equal(result["flat_high"], result["flat"][::-1]), "offset failure")
    for side in ("pit", "hill"):
        require(np.array_equal(result[side], result["flat"]) == (case == "null"),
                "incorrect null identity")
    physical_row = dict(max_residual_m=worst, swap_rms=rms(diff),
                        pit_vs_flat_rms=rms(result["pit"]-result["flat"]),
                        **{side+"_sha256": array_digest(result[side]) for side in result})
    return result, physical_row


def reference(case):
    return H+BIAS.get(case, 0.), (.4 if case == "offset" else 0.)


def pilot():
    col, row = np.meshgrid(axis, axis)
    images = np.stack([.2+.07*np.sin(.6*(col+v)+.35*row) for v in (-.4, .4)])
    return images, INITIAL["zero"], slopes(0)


def versions():
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__, threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads())
