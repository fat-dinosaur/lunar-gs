"""E018 custody only. Deterministic paired profiles with whole-line PSF."""
from copy import deepcopy
import hmac
import struct

import numpy as np

from ._truth import sample


__all__ = ["generate", "LEVELS", "SHIFTS", "EPSILONS"]

LEVELS = ("step", "mixed", "segments", "crater", "weak", "flat")
SHIFTS = (-1/64, 1/64, -1/8, 1/8, -3/8, 3/8)
EPSILONS = (2**-28, 2**-10)
_AMPS = (20, 16, 12, 10, 8)
_BANDS = ((32, 64), (128, 192), (264, 352), (436, 576), (640, 768))
_RIM = (40, 68, 46, 12, -22, -40, -49, -52, -51, -46, -38, -29, -16, -10, -18, -11)


def _draw(master, group, domain):
    prefix = b"E018/psf_pairs/v1/" + group.to_bytes(8, "big") + b"/" + domain.encode("ascii") + b"/"

    def stream():
        for count in range(1 << 64):
            digest = hmac.digest(master, prefix + count.to_bytes(8, "big"), "sha256")
            yield from struct.unpack(">8I", digest)

    words = stream()

    def integer(lo, hi):
        span = hi + 1 - lo
        limit = (1 << 32) // span * span
        for word in words:
            if word < limit:
                return lo + word % span
        raise OverflowError("random stream exhausted")

    return integer


def _profile(edges, values, modes=()):
    return {"edges64": edges, "values262144": [v * 1024 for v in values],
            "modes": [list(mode) for mode in modes]}


def _worlds(master, group):
    draw = _draw(master, group, "scene/step")
    edge = draw(-128, 128)
    levels = [draw(16, 39), draw(217, 240)]
    if draw(0, 1):
        levels.reverse()
    step = _profile([edge], levels)

    draw = _draw(master, group, "scene/mixed")
    base = draw(120, 136)
    waves = [(a, draw(*band), draw(0, 767))
             for a, band in zip(_AMPS, _BANDS, strict=True)]
    edge = draw(-128, 128)
    delta = 8 if draw(0, 1) else -8
    mixed = _profile([edge], [base - delta, base + delta],
                     [(a * 1024, w, p) for a, w, p in waves])
    weak = {"edges64": [edge], "values262144": [base * 1024 - delta, base * 1024 + delta],
            "modes": [list(mode) for mode in waves]}
    flat = _profile([], [base])

    draw = _draw(master, group, "scene/segments")
    edges = [64 * i + draw(-24, 24) for i in range(-12, 13)]
    high = draw(0, 1)
    segments = _profile(edges, [draw(217, 240) if (j + high) % 2 else draw(16, 39)
                                for j in range(26)])

    draw = _draw(master, group, "scene/crater")
    center, stride, base = draw(-32, 32), draw(16, 32), draw(120, 136)
    rim = _RIM[::-1] if draw(0, 1) else _RIM
    crater = _profile([center + i * stride for i in range(-8, 9)],
                      [base] + [base + h for h in rim] + [base])
    return dict(step=step, mixed=mixed, segments=segments, crater=crater, weak=weak, flat=flat)


def generate(master: bytes, group: int) -> list[dict]:
    """Build one paired group for custody. Only y, z and eps are observations.

    Coordinates -8 through +8. Slice [4:13] for the short window. No file I/O,
    seed creation, process-wide random state, prediction or validation access.
    """
    if type(master) is not bytes or len(master) != 32:
        raise ValueError("master must be exactly 32 bytes")
    if type(group) is not int or not 0 <= group < 2**64:
        raise ValueError("group must be an unsigned 64-bit integer")
    worlds = _worlds(master, group)
    rows = []
    for level in LEVELS:
        scene = worlds[level]
        family = "mixed" if level in ("weak", "flat") else level
        draw = _draw(master, group, "noise/" + family)
        noise = [[draw(-3072, 3072) for _ in range(17)] for _ in range(2)]
        ey, ez = np.asarray(noise, dtype=np.float64) / 4096
        metadata = {"version": 1, "group": group, "scene": scene, "noise4096": noise}
        ideal_y, dy = sample(scene, 0)
        for d in SHIFTS:
            ideal_z, dz = sample(scene, int(64 * d))
            for eps in EPSILONS:
                rows.append(dict(level=level, d=d, eps=eps,
                                 y=ideal_y + eps * ey, z=ideal_z + eps * ez,
                                 ideal_y=ideal_y.copy(), ideal_z=ideal_z.copy(),
                                 dy=dy.copy(), dz=dz.copy(), metadata=deepcopy(metadata)))
    return rows
