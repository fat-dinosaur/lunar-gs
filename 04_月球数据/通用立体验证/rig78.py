"""R384. Geometry and evidence only. Physical lengths in metres, integer pixel centres."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from hashlib import sha256
import json
import math

import numpy as np
from PIL import Image

from .access import camera_only, checked_bytes, pinned, require, verify_png


SCENE = "Adirondack-perfect"
SOURCES = ("calib.txt", "im0.png", "im1.png")
Y0, H, W = 768, 432, 2880
X0, NX, NY, TOP = 1184, 512, 384, 802
N = NX*NY
NATIVE = np.s_[TOP-Y0:TOP-Y0+NY, X0:X0+NX]
MIN_D, LEVELS = -209, 1376
MAX_D = MIN_D+LEVELS-1
NEAR, FAR = .21, 120.
DELTA = 209.059


@dataclass(frozen=True)
class Lens:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    base: float

    def __post_init__(self):
        require(type(self.width) is int and type(self.height) is int
                and min(self.width, self.height, self.fx, self.fy, self.base) > 0
                and np.isfinite(list(asdict(self).values())).all(), "invalid lens")

    @property
    def fb(self):
        return self.fx*self.base

    def parameter(self, n=4):
        """p=(u,v,D) chart for geometry only. Render with the ORIGINAL lens."""
        require(type(n) is int and n > 0 and not self.width % n and not self.height % n,
                "chart must have integer sizes")
        return Lens(self.width//n, self.height//n, self.fx/n, self.fy/n,
                    (self.cx+.5)/n-.5, (self.cy+.5)/n-.5, self.base)

    def xyz(self, uv, D):
        uv = np.asarray(uv, np.float64)
        D = np.asarray(D, np.float64)
        require(uv.ndim >= 1 and uv.shape[-1] == 2 and np.isfinite(uv).all() and
                np.all(np.isfinite(D) & (D > 0)), "positive corrected disparity required")
        z = self.fb/D
        x, y, z = np.broadcast_arrays((uv[..., 0]-self.cx)*z/self.fx,
                                      (uv[..., 1]-self.cy)*z/self.fy, z)
        return np.stack((x, y, z), axis=-1)

    def project(self, xyz, eye):
        p = np.asarray(xyz, np.float64)
        require(eye in (0, 1) and p.ndim >= 1 and p.shape[-1] == 3
                and np.isfinite(p).all() and (p[..., 2] > 0).all(), "xyz")
        return (p[..., :2]-[eye*self.base, 0.])*[self.fx, self.fy]/p[..., 2:]+[self.cx, self.cy]

    def guarded(self, uv):
        """Project-side .65 width/height ray guard, not a GPU test."""
        return np.all(np.abs(np.asarray(uv)-[self.cx, self.cy]) <=
                      .65*np.array([self.width, self.height]), axis=-1)


def interval(lo, hi, c):
    """Integer bounds including both ends, nearly symmetric around any principal point.

    Preserve all required centres. Round start down to a multiple of three, width up
    to a multiple of 16. No constraint that the unpadded principal point is on-image.
    """
    require(hi >= lo and all(math.isfinite(v) for v in (lo, hi, c)), "bad interval")
    origin = 3*math.floor(min(lo, 2*c-hi)/3)
    span = 16*math.ceil((max(hi, 2*c-origin)-origin+1)/16)
    require(max(abs(c-origin), abs(c-origin-span+1)) <= .65*span, "frustum guard")
    return origin, span


# For this permitted strip: virtual x = native left x - AX, x_R(native) = x + AX + DELTA.
AX, VW = interval(-math.ceil(DELTA), W-1, 1445.077)
LENS = Lens(VW, H, 4161.221, 4161.221, 1445.077-AX, 984.186-Y0, .176252)
CORE = np.s_[TOP-Y0:TOP-Y0+NY, X0-AX:X0-AX+NX]


def virtual(q_native, *, n=1):
    """(left u, left v, d) raw integer-centre axes to the p chart, n=1 for physical Rig."""
    q = np.asarray(q_native, dtype=np.float64)
    require(q.ndim >= 1 and q.shape[-1] == 3 and np.isfinite(q).all(), "native coordinates")
    LENS.parameter(n)
    return (q+[-AX+.5, -Y0+.5, DELTA])/n-[.5, .5, 0.]


def native(p, *, n=1):
    q = np.asarray(p, dtype=np.float64)
    require(q.ndim >= 1 and q.shape[-1] == 3 and np.isfinite(q).all(), "chart coordinates")
    LENS.parameter(n)
    return (q+[.5, .5, 0.])*n+[AX-.5, Y0-.5, -DELTA]


def check_camera(c):
    require((c.width, c.height) == (W, 1988) and c.first_center == .5, "image size or axis")
    known = [4161.221, 1445.577, 1654.636, 984.686, 176.252, DELTA]
    require(np.allclose([c.f, c.cx0, c.cx1, c.cy, c.baseline_mm, c.doffs],
                        known, rtol=0., atol=1.e-9) and abs(c.delta-DELTA) < 1.e-9, "calibration")
    require((AX, VW) == (-210, 3312) and
            np.allclose(c.principal(0), [LENS.cx+AX, LENS.cy+Y0], rtol=0., atol=1.e-9)
            and abs(LENS.base*1e3-c.baseline_mm) < 1.e-9, "rig mismatch")


def source_files(root):
    """Exactly three pinned files of the first scene. No directory scan or trailing fields."""
    pins = pinned()
    raw = {name: checked_bytes(root, SCENE, name, pins) for name in SOURCES}
    c, six = camera_only(raw["calib.txt"])
    require(six == raw["calib.txt"], "geometry-only file required")
    check_camera(c)
    for name in SOURCES[1:]:
        verify_png(raw[name], c)
    return raw


def gray_band(data):
    with Image.open(BytesIO(data), formats=("PNG",)) as im:
        require(im.mode == "RGB" and im.size == (W, 1988), "RGB8")
        a = np.asarray(im.crop((0, Y0, W, Y0+H)), dtype=np.uint32)
    return ((299*a[..., 0]+587*a[..., 1]+114*a[..., 2]+500)//1000).astype("u1")


def canvas(gray):
    """One horizontal resampling. Phase and normalization applied as one rational factor."""
    require(gray.shape == (2, H, W) and gray.dtype == np.uint8, "native mono")
    images = np.zeros((2, H, VW), dtype="<f4")
    valid = np.zeros_like(images, dtype=bool)
    for eye in (0, 1):
        x1000 = (np.arange(VW)+AX)*1000+eye*209059
        col, rem = np.divmod(x1000, 1000)
        nxt = col+(rem != 0)
        j = np.flatnonzero((col >= 0) & (nxt < W))
        val = (gray[eye][:, col[j]]*(1000-rem[j])+gray[eye][:, nxt[j]]*rem[j])
        images[eye][:, j] = val/255000.
        valid[eye][:, j] = True
    return images, valid


def prepare(root):
    raw = source_files(Path(root))
    gray = np.stack([gray_band(raw[f]) for f in SOURCES[1:]])
    images, valid = canvas(gray)
    return dict(gray8=gray, images=images, valid=valid,
                # [width,height,fx,fy,cx,cy,base_m] and [x0,y0,x1,y1] in full virtual axes.
                rig=np.array(list(asdict(LENS).values()), dtype="<f8"),
                core=np.array([X0-AX, TOP-Y0, X0-AX+NX, TOP-Y0+NY], dtype="<i4"),
                # virtual origin in each eye's native sensor coordinates
                origins=np.array([[AX, Y0], [AX+DELTA, Y0]], dtype="<f8"))


def array_id(data):
    a = np.ascontiguousarray(data)
    require(a.dtype.kind in "buif", "plain numeric arrays only")
    desc = {"shape": list(a.shape), "dtype": a.dtype.str}
    h = sha256(json.dumps(desc, sort_keys=True, separators=(",", ":")).encode("ascii")+b"\n")
    h.update(memoryview(a).cast("B"))
    return dict(**desc, sha256=h.hexdigest())


def fingerprint(arrays):
    return {k: array_id(v) for k, v in sorted(arrays.items())}


def file_id(path):
    with Path(path).open("rb") as f:
        return sha256(f.read()).hexdigest()


def certified(path, entry):
    """Fail closed before returning any arrays. Pass the trusted public entry for this file."""
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and file_id(p) == entry["sha256"], "file mismatch")
    with np.load(p, allow_pickle=False) as arrays:
        require(sorted(arrays.files) == sorted(entry["arrays"]), "wrong members")
        result = {key: arrays[key] for key in arrays.files}
    require(fingerprint(result) == entry["arrays"], "array mismatch")
    return result
