"""Artificial rasters only. Nothing here loads or calls the real projection model."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from primary_reader import CAMERA, PIDS, Window
from primary_reader.reader import _decode

from .screen import ANCHORS, limits

U0 = 2520
V0 = 26000
SPAN = 2220
ROWS = 250


@dataclass(frozen=True)
class Case:
    name: str
    disparity: int
    expected: tuple
    flat: bool = False


# The screen never receives Case or seed. "expected" refers to constructed matches.
CASES = (
    Case("texture", 0, (0,), True),
    Case("drift_minus", -12, (-12,), True),
    Case("drift_zero", 0, (0,), True),
    Case("drift_plus", 12, (12,), True),
    Case("gain_bias", 1500, (1500,)),
    Case("weak", 0, (), True),
    Case("ramp", 0, (), True),
    Case("period64", 0, (-64, 0, 64), True),
    Case("twin", -1500, (-1500, 2500)),
    Case("masked_twin", -1500, (2500,)),
    Case("saturation", 0, (), True),
    Case("edge", 3518, (3517.75,)),
    Case("lighting", 0, (), True),
    Case("between", 0, (.25, 1000)),
    Case("far", -2400, (-2400,)),
)


class Hit(NamedTuple):
    sample: np.ndarray
    line: np.ndarray
    margin: np.ndarray
    valid: np.ndarray


class Toy:
    # Test double for check_camera. PID is an interface key, not a real exposure.
    site, nl, span, _exact = "primary", 52224, CAMERA, None
    pitch, f, k, bore = -.007, 701.57, 1.83e-5, 2496.

    def __init__(self, index):
        self.pid, self.sign = PIDS[index], (1, -1)[index]

    def project(self, east, north, height, *, min_margin):
        u, v = np.broadcast_arrays(U0-1.5*east+self.sign*.5*height, V0+1.5*north)
        m = np.minimum(np.minimum(u-23.5, 5023.5-u), np.minimum(v+.5, self.nl-.5-v))
        return Hit(u, v, m, m >= min_margin)


def cameras():
    return {p: Toy(i) for i, p in enumerate(PIDS)}


def field(seed, width):
    """Integer low-pass plus integer floor. Rows are repeated in strips of 3."""
    rng = np.random.Generator(np.random.PCG64(seed))
    a = rng.integers(-7500, 7501, ((2*ROWS+3)//3, width), dtype=np.int16)
    b = np.zeros_like(a, dtype=np.int32)
    for dx in range(-5, 6):
        b += (6-abs(dx))*np.roll(a, dx, axis=1)
    return (10000+b//36).astype(np.int16)


def _plant(image, side):
    # Two exact coincidences at 0.25 m (between samples) and 1000 m.
    for j, (e, n) in enumerate(ANCHORS):
        a = 256*(1 if j % 2 else -1)
        b = 4096*(1 if j % 4 < 2 else -1)
        y = int(ROWS+1.5*n)
        for offset, bias in ((0, -side*b//8), (side*500, 0)):
            x = int(SPAN-1.5*e)+offset
            for dx in (-1, 0, 1):
                image[y-1:y+2, x+dx] = 10000+a+b*dx+bias


def blocks(k):
    limits(k)
    spec = CASES[k+7]
    seed = 149000+k+7
    name = spec.name
    period = {"period64": 64, "twin": 4000, "masked_twin": 4000}.get(name, 8192)
    seed = 149008 if name == "masked_twin" else seed
    base = field(seed, period)
    w = Window(V0+384*k-ROWS, V0+384*k+ROWS+1, U0-SPAN, U0+SPAN+1)
    output = {}
    for i, p in enumerate(PIDS):
        sign = (1, -1)[i]
        if name == "between" and i:
            base = field(seed+100, period)
        idx = (np.arange(-SPAN, SPAN+1)-sign*(spec.disparity//2)) % period
        row = base[:, idx]
        if name == "weak":
            row = 10000+(row-10000)//256
        if name == "ramp":
            row = np.broadcast_to(12000+4*np.arange(-SPAN, SPAN+1), row.shape).astype(np.int16)
        if name == "gain_bias" and i:
            row = row+row//2-2000
        if name == "lighting" and i:
            row = row.copy()
            row[len(row)//2:] += 8000
        raw = np.repeat(row, 3, axis=0)[:w.shape[0]].astype("<i2", order="C")
        if name == "between":
            _plant(raw, sign)
        if name == "masked_twin" and not i:
            raw[ROWS, SPAN-750] = -32768
        if name == "saturation" and i:
            raw[ROWS, SPAN] = -32764
        output[p] = _decode(p, w, raw.tobytes(), None)
        del raw
    return output
