"""Fixed stereo geometry. Use only the photographic calibration for reconstruction."""
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(42)

SIZE = (1936, 1216)
VIEWS = tuple(f'{pose}_{sun}' for pose in 'ABC' for sun in (30, 270))


def calib_file(path: Path):
    rows = {}
    for line in path.read_text('ascii').splitlines():
        name, numbers = line.split(':')
        rows[name] = np.array(numbers.split(), dtype=float)
    if tuple(rows['IMAGE_WIDTH_HEIGHT']) != SIZE:
        raise ValueError('Incorrect camera dimensions')
    return rows


@dataclass
class Rig:
    intrinsics: tuple
    distortion: tuple
    rotation: np.ndarray
    translation: np.ndarray
    rectify: tuple
    K: np.ndarray
    baseline_m: float


def rig_from_file(path: Path):
    rows = calib_file(path)
    k = tuple(rows['CAMERA_MATRIX_' + side].reshape(3, 3) for side in ('LEFT', 'RIGHT'))
    d = tuple(rows['DISTORTION_COEFFICIENTS_' + side] for side in ('LEFT', 'RIGHT'))
    r, t = rows['ROTATION_MATRIX'].reshape(3, 3), rows['TRANSLATION_VECTOR']
    rl, rr, pl, pr, *_ = cv.stereoRectify(
        k[0], d[0], k[1], d[1], SIZE, r, t, flags=cv.CALIB_ZERO_DISPARITY, alpha=0)
    baseline = -pr[0, 3] / pr[0, 0]
    if not (0.30 < baseline < 0.31 and np.allclose(pl[:, :3], pr[:, :3])
            and np.isclose(baseline, np.linalg.norm(t)) and pr[1, 3] == 0):
        raise ValueError('Inconsistent rectified projection')
    return Rig(k, d, r, t, (rl, rr), pl[:, :3].copy(), float(baseline))


def roi():
    out = np.zeros(SIZE[::-1], bool)
    out[32:-32, 400:-32] = True
    return out
