"""E016 synthetic worlds. Only codes and initial_m belong in an inference record."""
from copy import deepcopy
from hashlib import sha256
from math import isqrt

import numpy as np

from .sensor import M, N, PIECES, X, check_height, observe, require


LEVELS = ("a_pit", "a_hill", "b_pit", "b_hill", "weak_pit", "weak_hill",
          "null_pit", "null_hill")
__all__ = ["LEVELS", "generate", "witness"]
_CROP = slice(8, 8 + N)


def _rng(master, group, domain):
    require(type(master) is bytes and len(master) == 32, "expected 32-byte master")
    require(type(group) is int and 0 <= group < 2**64, "expected uint64 group number")
    key = master[:16] if domain == "plane" else master[16:]
    tag = b"E016/paired_relief/v1/" + domain.encode("ascii") + b"/"
    seed = sha256(tag + group.to_bytes(8, "big") + key).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(seed, "big")))


def _plane(rng, x, y):
    b = int(rng.integers(-16, 17))
    p, q = map(int, rng.choice([-2, -1, 1, 2], size=2))
    return b + p * (x - 16) + q * (y - 16), [b, p, q]


def _radius(dx, dy, square):
    if square:
        return np.maximum(abs(dx), abs(dy))
    r2 = dx**2 + dy**2
    return np.fromiter(map(isqrt, r2.flat), dtype=np.int64).reshape(r2.shape)


def _relief(rng, x, y):
    cx, cy = map(int, rng.integers(14, 19, size=2))
    dx, dy = map(int, rng.integers(-3, 4, size=2))
    square = bool(rng.integers(2))
    radius, cap, weight, small = [int(rng.integers(a, b+1)) for a, b in
                                  ((11, 13), (2, 3), (10, 12), (4, 6))]
    main = _radius(x - cx, y - cy, square)
    sub = _radius(x - cx - dx, y - cy - dy, not square)
    h = (weight * np.clip(radius - main, 0, radius - cap)
         + (14 - weight) * np.maximum(0, small - sub))
    meta = dict(center_xy=[cx, cy], satellite_xy=[cx + dx, cy + dy],
                shape="square" if square else "disk", radius_m=radius,
                cap_radius_m=cap, satellite_radius_m=small, main_weight_64=weight)
    return h, meta


def _bands(rng):
    """Random 1–4 m runs in short horizontal bands, with subpixel phase."""
    out = np.empty((N, PIECES), dtype=bool)
    y = 0
    while y < N:
        phase = int(rng.integers(64))
        count = (PIECES + 63 + 15) // 16  # even the shortest runs cover the crop
        widths = rng.integers(16, 65, size=count)
        runs = (np.arange(count) + rng.integers(2)) % 2
        span = int(rng.integers(1, 5))
        out[y:y+span] = np.repeat(runs, widths)[phase:phase+PIECES]
        y += span
    return out


def _field(rng, scale):
    """Samples at material midpoints with denominator (32*scale)**2."""
    step = 32 * scale
    x, fx = np.divmod(2 * np.arange(PIECES, dtype=np.int64) + 1 + rng.integers(step), step)
    y, fy = np.divmod(32 * np.arange(N, dtype=np.int64)[:, None] + rng.integers(step), step)
    v = rng.integers(-1024, 1025, size=(int(y.max())+2, int(x.max())+2), dtype=np.int64)
    top = (step - fx) * v[y, x] + fx * v[y, x+1]
    bottom = (step - fx) * v[y+1, x] + fx * v[y+1, x+1]
    return (step - fy) * top + fy * bottom


def _tone(rng, light):
    dark = 4 * rng.integers(8, 41, size=light.shape, dtype=np.int64)
    return np.where(light, 4096 - dark, dark)


def _components(master, group):
    def rng(domain):
        return _rng(master, group, domain)

    x, y = np.meshgrid(X, np.arange(N, dtype=np.int64))
    plane, params = _plane(rng("plane"), x, y)
    check_height(plane)
    relief, metadata = _relief(rng("relief"), x, y)
    shifts = list(map(int, rng("shift").choice([*range(-8, 0), *range(1, 9)], size=2)))
    noise = rng("noise").integers(-4, 5, size=(2, N, N), dtype=np.int64)
    a = _tone(rng("tone_a"), _bands(rng("bands")))
    # Coarse denominator is 9 times larger, so raw 1:3 gives normalized 3:1.
    field = _field(rng("coarse"), 3) + 3 * _field(rng("fine"), 1)
    b = _tone(rng("tone_b"), field >= 0)
    materials = (a, b, 2048 + (a - 2048) // 4, np.full_like(a, 2048))
    metadata.update(plane_64=params, shifts_128=shifts)
    return plane, relief, materials, shifts, noise, metadata


def _group(master, group):
    plane, relief, materials, shifts, noise, metadata = _components(master, group)
    initial = plane[:, _CROP].astype(np.float64) / 64
    previous = None
    for i, level in enumerate(LEVELS):
        terrain = plane + (1 if i % 2 else -1) * relief
        codes, boxes = observe(terrain, materials[i // 2], shifts, noise)
        if level.startswith("null_"):
            require((boxes == M * 2048).all(), "nonuniform null projection")
            if previous is not None:
                require(np.array_equal(previous, codes), "null pair must be identical")
            previous = codes
        meta = deepcopy(metadata)
        meta["material"] = level.split("_")[0]
        scene = dict(codes=codes, initial_m=initial.copy(),
                     truth_m=terrain[:, _CROP].astype(np.float64) / 64,
                     level=level, metadata=meta)
        yield scene, boxes[:, :, 1:-1].copy()


def generate(master: bytes, group: int) -> list[dict]:
    """Generate all eight paired scenes for the custodian in LEVELS order."""
    return [scene for scene, _ in _group(master, group)]


def witness(master: bytes, group: int) -> list[np.ndarray]:
    """Regenerate private inner box numerators (denominator 2048) in LEVELS order."""
    return [values for _, values in _group(master, group)]
