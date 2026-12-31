"""Image-independent rectified stereo geometry. Pixel centers at integers, metric XYZ in m."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
import numpy as np

from .access import Camera, require


def _points(x, width):
    a = np.asarray(x, np.float64)
    require(a.ndim >= 1 and a.shape[-1] == width and np.all(np.isfinite(a)), "invalid coordinates")
    return a


def _positive(x):
    a = np.asarray(x, np.float64)
    require(np.all(np.isfinite(a) & (a > 0)), "expected finite positive geometry")
    return a


def depth_m(cam: Camera, native_d):
    """Left-frame axial depth from native left-minus-right disparity in pixels."""
    return cam.f*(cam.baseline_mm/1000.)/_positive(np.asarray(native_d, float)+cam.delta)


@dataclass(frozen=True)
class Warp:
    """Source crop origin in pixel-center units *before* resizing, including any halo."""
    x: float
    y: float
    sx: float = 1.
    sy: float = 1.

    def __post_init__(self):
        require(all(isfinite(a) for a in (self.x, self.y, self.sx, self.sy))
                and min(self.sx, self.sy) > 0, "bad transform")

    def forward(self, uv):
        return (_points(uv, 2)-[self.x, self.y]+.5)*[self.sx, self.sy]-.5

    def inverse(self, uv):
        return (_points(uv, 2)+.5)/[self.sx, self.sy]-.5+[self.x, self.y]

    def intrinsics(self, cam: Camera, eye: int):
        require(eye in (0, 1), "eye must be 0 or 1")
        cx, cy = self.forward(cam.principal(eye))
        return np.array([[self.sx*cam.f, 0., cx], [0., self.sy*cam.f, cy], [0., 0., 1.]])


@dataclass(frozen=True)
class PairGrid:
    cam: Camera
    left: Warp
    right: Warp

    def __post_init__(self):
        require((self.left.sx, self.left.sy) == (self.right.sx, self.right.sy),
                "both eyes must use the same scales")

    @property
    def offset(self):
        return self.left.sx*(self.cam.delta+self.left.x-self.right.x)

    @property
    def row_delta(self):
        """Left row minus right row after cropping."""
        return self.left.sy*(self.right.y-self.left.y)

    def to_native_d(self, output_d):
        return np.asarray(output_d, float)/self.left.sx + (self.left.x-self.right.x)

    def to_output_d(self, native_d):
        return self.left.sx*(np.asarray(native_d, float)+(self.right.x-self.left.x))

    def project_m(self, xyz):
        """Analytic projection into transformed eyes, no claim of in-frame visibility."""
        p = _points(xyz, 3)
        z = _positive(p[..., 2:])
        c = self.cam
        a = p[..., :2]*c.f/z+c.principal(0)
        b = (p[..., :2]-[c.baseline_mm/1000., 0.])*c.f/z+c.principal(1)
        return self.left.forward(a), self.right.forward(b)

    def unproject_m(self, uv_left, output_d):
        uv = self.left.inverse(uv_left)
        c = self.cam
        z = self.left.sx*c.f*(c.baseline_mm/1000.)/_positive(np.asarray(output_d, float)+self.offset)
        cx, cy = c.principal(0)
        x, y, z = np.broadcast_arrays((uv[..., 0]-cx)*z/c.f,
                                      (uv[..., 1]-cy)*z/c.f, z)
        return np.stack((x, y, z), axis=-1)


@dataclass(frozen=True)
class Layout(PairGrid):
    width: int
    height: int
    # left evaluation domain inside the padded virtual images, half-open (x0,y0,x1,y1)
    core: tuple[int, int, int, int]

    def __post_init__(self):
        super().__post_init__()
        x, y, r, b = self.core
        require(all(type(q) is int for q in (self.width, self.height, x, y, r, b))
                and 0 <= x < r <= self.width and 0 <= y < b <= self.height,
                "invalid core")
        require(abs(self.offset) < 1e-9 and self.row_delta == 0, "unequal virtual principal points")

    def rig(self):
        """Keywords for ellipsoid_gs.field.Rig, which assumes identical intrinsics and metres."""
        k = self.left.intrinsics(self.cam, 0)
        return dict(width=self.width, height=self.height, fx=float(k[0, 0]), fy=float(k[1, 1]),
                    cx=float(k[0, 2]), cy=float(k[1, 2]), base=self.cam.baseline_mm/1000.)

    def source_grid(self, eye):
        """Broadcastable input coordinates of all output grid centers."""
        require(eye in (0, 1), "eye")
        t = (self.left, self.right)[eye]
        return ((np.arange(self.width)[None, :]+.5)/t.sx-.5+t.x,
                (np.arange(self.height)[:, None]+.5)/t.sy-.5+t.y)

    def masks(self):
        """Per-eye physical interpolation support only, not visibility or valid disparity."""
        return np.stack([inside(*self.source_grid(i), self.cam.width, self.cam.height)
                         for i in (0, 1)])

    def right_native(self, uv_left, D):
        """Native target coordinates for a positive virtual disparity D in output pixels."""
        uv = _points(uv_left, 2)
        x, y = np.broadcast_arrays(uv[..., 0]-_positive(D), uv[..., 1])
        return self.right.inverse(np.stack((x, y), axis=-1))

    def right_support(self, uv_left, D):
        """Separate raw sensor limits from virtual clipping and interpolation.

        Queries are left output positions and positive output disparities. Does not
        test the left position, visibility, texture, saturation or descriptor halo.
        """
        uv = _points(uv_left, 2)
        x, y = np.broadcast_arrays(uv[..., 0]-_positive(D), uv[..., 1])
        q = self.right_native(uv, D)
        source = inside(q[..., 0], q[..., 1], self.cam.width, self.cam.height)
        canvas = inside(x, y, self.width, self.height)
        # The warp is increasing per axis; the extreme active taps suffice.
        ok = canvas & source
        for edge in (np.floor, np.ceil):
            t = self.right.inverse(np.stack((edge(x), edge(y)), axis=-1))
            ok = ok & inside(t[..., 0], t[..., 1], self.cam.width, self.cam.height)
        return {"native": source, "canvas": canvas, "via_canvas": ok}


def center(cam: Camera, *, size=(512, 384), scale=1., dmax=None, radius=0):
    """Common K. Native core (width,height), isotropic resize, optional output-pixel context.

    dmax=None: include both entire horizontal fields in the virtual coordinate system.
    dmax=0, radius=0: compact core only. Otherwise supply an a priori positive disparity
    limit and the interpolation/descriptor support radius (both in output px).
    """
    w, h = size
    require(all(type(q) is int for q in (w, h, radius)) and radius >= 0
            and 0 < w <= cam.width and 0 < h <= cam.height, "invalid size or radius")
    require(type(scale) in (int, float) and isfinite(scale) and scale > 0, "bad scale")
    require(float(w*scale).is_integer() and float(h*scale).is_integer(),
            "choose scale with integral core dimensions")
    x = (cam.width-w)//2
    y = (cam.height-h)//2
    if dmax is None:
        left_pad = ceil((x+max(0., cam.delta))*scale)+radius
        right_pad = ceil((cam.width-(x+w)+max(0., -cam.delta))*scale)+radius
    else:
        require(type(dmax) in (int, float) and isfinite(dmax) and dmax >= 0, "bad dmax")
        left_pad, right_pad = ceil(dmax)+radius, radius
    a, b = x-left_pad/scale, y-radius/scale
    outw, outh = int(w*scale), int(h*scale)
    return Layout(cam, Warp(a, b, scale, scale), Warp(a+cam.delta, b, scale, scale),
                  outw+left_pad+right_pad, outh+2*radius,
                  (left_pad, radius, left_pad+outw, radius+outh))


def inside(x, y, w, h):
    return (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)


def bilinear(rgb, x, y, mask=None):
    """Positive-weight support only. Invalid output is NaN plus a false mask.

    Accepts (H,W,3) data and broadcastable x,y arrays. With a previous warp, supply
    its mask as well. For best accuracy sample the native right image just once.
    """
    rgb = np.asarray(rgb)
    require(rgb.ndim == 3 and rgb.shape[2] == 3 and min(rgb.shape) > 0 and
            rgb.dtype.kind in "fui", "expected nonempty RGB")
    h, w = rgb.shape[:2]
    if mask is not None:
        require(isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and
                mask.shape == (h, w) and not np.ma.isMaskedArray(mask), "invalid input mask")
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    ok = inside(x, y, w, h)
    # Substitute index 0 only for safe array access. Invalid results stay invalid.
    u, v = np.where(ok, x, 0.), np.where(ok, y, 0.)
    x0, x1 = np.floor(u).astype(np.intp), np.ceil(u).astype(np.intp)
    y0, y1 = np.floor(v).astype(np.intp), np.ceil(v).astype(np.intp)
    if mask is not None:
        ok = ok & mask[y0, x0] & mask[y1, x0] & mask[y0, x1] & mask[y1, x1]
    wx = (u-x0)[..., None].astype(np.float32)
    wy = (v-y0)[..., None].astype(np.float32)
    a = (1-wx)*rgb[y0, x0]+wx*rgb[y0, x1]
    b = (1-wx)*rgb[y1, x0]+wx*rgb[y1, x1]
    c = (1-wy)*a+wy*b
    ok = ok & np.isfinite(c).all(axis=-1)
    return np.where(ok[..., None], c, np.nan), ok
