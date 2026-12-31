"""R366. Import by placing 04_月球数据 on sys.path, then import 通用立体验证 as mb."""
from dataclasses import dataclass
from io import BytesIO
import numpy as np
from PIL import Image

from .access import Camera, FILES, SCENES, checked_bytes, pinned, require, verify_scene
from .geometry import Layout, PairGrid, Warp, bilinear, center, depth_m, inside


@dataclass(frozen=True)
class Pair:
    layout: Layout
    rgb: np.ndarray       # [2,H,W,3], float32, encoded RGB counts, NaN beyond support
    valid: np.ndarray     # [2,H,W], bool

    @property
    def core(self):
        x, y, r, b = self.layout.core
        return np.s_[y:b, x:r]


def resample(layout, native):
    """One bilinear pass from native RGB per eye. No content-dependent operations."""
    require(len(native) == 2, "need two eyes")
    h, w = layout.height, layout.width
    require(h*w <= 16_000_000, "unreasonable output size")
    rgb = np.empty((2, h, w, 3), np.float32)
    valid = np.empty((2, h, w), bool)
    for i, img in enumerate(native):
        require(img.shape == (layout.cam.height, layout.cam.width, 3)
                and img.dtype == np.uint8, "expected native RGB8")
        x, y = layout.source_grid(i)
        for j in range(0, h, 64):
            sl = slice(j, j+64)
            rgb[i, sl], valid[i, sl] = bilinear(img, x, y[sl])
    return Pair(layout, rgb, valid)


def load_development(cache, *, scene=SCENES[0], **options):
    """Only Adirondack is enabled for decoding. Other candidates are metadata-only here."""
    require(scene == SCENES[0], "reserved for later frozen validation")
    pins = pinned()
    cam = verify_scene(cache, scene, pins)
    layout = center(cam, **options)
    native = []
    for name in FILES[1:]:
        data = checked_bytes(cache, scene, name, pins)
        with Image.open(BytesIO(data), formats=("PNG",)) as im:
            native.append(np.asarray(im))
    return resample(layout, native)
