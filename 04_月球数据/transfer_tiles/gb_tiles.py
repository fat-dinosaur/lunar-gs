"""Giordano Bruno development tiles. All coordinates use original CDR pixel centers."""
from contextlib import contextmanager
import hashlib
import math

import numpy as np

import gb_search
from gb_context import (GRID, H, HASHES, MID, N, PIDS, PLAN, PRIMARY, R, SECONDARY,
                        TileRejected, allowed, raw_strip, session, site_for)


def _v(x):
    x = np.asarray(x, float)
    if x.shape[-1:] != (3,) or not np.isfinite(x).all():
        raise ValueError("expected finite (...,3)")
    return x


def grid_to_moon(pair, model, crh):
    xyz = (_v(crh)-[MID, MID, 0])*[GRID, GRID, 1]
    return np.array(model["origin_m"])+pair.ground(xyz) @ np.array(model["axes"]).T


def moon_to_grid(pair, model, moon_m):
    esu = (_v(moon_m)-model["origin_m"]) @ np.array(model["axes"])
    return pair.local(esu)/[GRID, GRID, 1]+[MID, MID, 0]


def native_from_esu(pair, model, diag, esu_m):
    x = _v(esu_m)
    if (np.any(abs(x[..., 2]) > H+1e-9) or
            np.any(np.linalg.norm(x[..., :2], axis=-1) > diag["validation_radius_m"]+1e-9)):
        raise TileRejected("outside_validated_prism")
    uv = np.stack([b+x @ a.T for b, a in zip(pair.b, pair.A)], axis=-2)
    for i, pid in enumerate(model["pids"]):
        lo, hi = model["strip_bounds_px"][i]
        if not np.all((uv[..., i, :] >= lo) & (uv[..., i, :] < hi)):
            raise TileRejected("outside_development_strip", pid=pid)
    return uv


class _Camera:
    """Observed = raw projection + line shift. Undo the shift on the ray path."""
    def __init__(self, c, delta):
        self.cam, self.delta = c, float(delta)
        self.pid, self.span, self.nl = c.pid, c.span, c.nl
        self.lo, self.hi = PLAN["allowed_rows"][PIDS.index(c.pid)]

    def inside(self, s, l):
        return (self.cam.inside(s, l) and self.lo-.5 <= l < self.hi-.5 and
                self.lo-.5 <= l-self.delta < self.hi-.5)

    def project(self, point):
        s, l = self.cam.project(point)
        if not self.inside(s, l+self.delta):
            raise TileRejected("exact_outside_strip", pid=self.pid)
        return s, l+self.delta

    def ray(self, s, l):
        if not self.inside(s, l):
            raise TileRejected("ray_outside_strip", pid=self.pid)
        return self.cam.ray(s, l-self.delta)


def _image(pair, i, strip, rect, extent, pid, rectify):
    left, top, right, bottom = rect
    allowed(pid, top, bottom)
    lo, dn = strip
    patch = np.ascontiguousarray(dn[top-lo:bottom-lo, left:right])
    if patch.shape != (bottom-top, right-left) or patch.min() < -32752:
        raise TileRejected("invalid_dn", pid=pid, rect=rect)
    # Label scale on these pinned v1.9 strips, zero offset.
    data = np.full((bottom-top, 5064), np.nan, np.float32)
    data[:, left:right] = patch.astype(np.float32)*np.float32(3.05185094759972e-05)
    image = pair.ortho_patch(data, top, i, N, GRID)
    output, details = rectify.radiometry(image, PLAN["percentiles"], PLAN["range"])
    if not np.isfinite(output).all():
        raise TileRejected("nonfinite_image", pid=pid)
    details.update(window_sl=rect, support_m=extent, valid_dn=patch.size,
                   window_sha256=hashlib.sha256(patch).hexdigest())
    return output, details


class _Reader:
    def __init__(self, context, mode, radius_m):
        self.pb, self._cams, self._folder, self.basis, self.derivative, self.rectify, self.gates = context
        self._img, self._fit = {}, {}
        self.mode, self.radius = mode, radius_m
        self.provenance = dict(plan=PLAN["id"], sha256=dict(zip(PIDS, HASHES)),
                               solution=PLAN["solution"], protocol=PLAN["protocol_sha256"])

    def _active(self):
        if self._cams is None:
            raise RuntimeError("closed reader")

    def _strips(self, ids):
        for pid in ids:
            if pid not in self._img:
                self._img[pid] = raw_strip(self._folder, pid)
        return [self._img[pid] for pid in ids]

    def locate(self, lon_deg, lat_deg):
        """Estimate a center once per session. A failure never falls back to a nearby height."""
        self._active()
        site = site_for(lon_deg, lat_deg)
        key = site["id"]
        if key not in self._fit:
            base = self.pb.geocentric(site["lat_deg"], site["lon_deg"], R)
            self._fit[key] = gb_search.locate([self._cams[p] for p in PRIMARY], self._strips(PRIMARY),
                                              base, self.basis(base), self.derivative)
        fit = self._fit[key]
        if self.radius is not None and abs(self.radius-(R+fit["height_m"])) > 1e-6:
            raise TileRejected("radius_disagrees_with_search")
        return dict(fit)

    def _camera(self, pid, delta):
        self._active()
        return _Camera(self._cams[pid], delta)

    def exact_project(self, model, moon_m, *, raw=False):
        """One ME point -> two (sample,line) predictions on the development strips."""
        point = _v(moon_m)
        if point.shape != (3,):
            raise ValueError("one point required")
        return np.array([self._camera(pid, 0 if raw else d).project(point)
                         for pid, d in zip(model["pids"], model["line_shifts_px"], strict=True)])

    def project_2010(self, moon_m):
        """Exact unadjusted 2010 development pixels, even if an affine tile was rejected."""
        point = _v(moon_m)
        if point.shape != (3,):
            raise ValueError("one point required")
        return np.array([self._camera(pid, 0.).project(point) for pid in SECONDARY])

    def exact_ray(self, model, i, uv, *, raw=False):
        """Observed native CDR pair member -> Ray(center [m], unit direction)."""
        d = 0 if raw else model["line_shifts_px"][i]
        return self._camera(model["pids"][i], d).ray(*uv)

    def intersect(self, model, uv, *, raw=False):
        """Measured pixels -> closest-ray midpoint [m], gap [m], angle [degrees]."""
        return self.pb.triangulate(*(self.exact_ray(model, i, uv[i], raw=raw) for i in (0, 1)))

    def read(self, lon_deg, lat_deg, *, line_mode=None):
        return self._read(lon_deg, lat_deg, PRIMARY, line_mode or self.mode)

    def read_2010(self, lon_deg, lat_deg):
        """Uncorrected developmental diagnostic only. Reuse the primary-only center."""
        return self._read(lon_deg, lat_deg, SECONDARY, "raw")

    def _read(self, lon, lat, ids, mode):
        if mode not in ("local", "raw"):
            raise ValueError("choose local or raw")
        fit = self.locate(lon, lat)
        site = site_for(lon, lat)
        d = fit["delta_px"] if mode == "local" else 0.
        shifts = [float(d), float(-d)]
        cams = [self._camera(k, v) for k, v in zip(ids, shifts)]
        radius = R+fit["height_m"]
        origin = self.pb.geocentric(site["lat_deg"], site["lon_deg"], radius)
        axes = self.basis(origin)
        try:
            uv = np.array([c.cam.project(origin) for c in cams])
            a = np.stack([self.derivative(c.cam, origin, axes, u) for c, u in zip(cams, uv)])
            b = uv+np.column_stack((np.zeros(2), shifts))
            pair = self.rectify.Pair.from_cameras(b, a)
            diag = self.gates.check_pair(cams, pair, origin, axes, self.pb.triangulate)
            support = [self.gates.support(c, pair, i, origin, axes) for i, c in enumerate(cams)]
            for pid, (rect, _) in zip(ids, support):
                allowed(pid, rect[1], rect[3])
            strips = self._strips(ids)
            images, stats = zip(*[_image(pair, i, strips[i], *support[i], pid, self.rectify)
                                  for i, pid in enumerate(ids)])
        except self.gates.TileRejected as exc:
            raise TileRejected(exc.code, **exc.details) from exc
        except TileRejected:
            raise
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            raise TileRejected("unusable_tile", reason=str(exc)) from exc
        model = dict(origin_m=origin.tolist(), axes=axes.tolist(), frame=self.pb.FRAME,
                     pids=list(ids), lon_deg=site["lon_deg"], lat_deg=site["lat_deg"], radius_m=radius,
                     reference_radius_m=R, solution=PLAN["solution"], height_m=fit["height_m"],
                     line_shifts_px=shifts, raw_b=uv.tolist(), line_mode=mode, site_id=site["id"],
                     bounds_px=[[[23.5, -.5], [5023.5, 52223.5]] for _ in ids],
                     strip_bounds_px=[[[23.5, c.lo-.5], [5023.5, c.hi-.5]] for c in cams])
        diag.update(sources=dict(zip(ids, stats)), role="development", context_m=0,
                    purpose="primary" if ids == PRIMARY else "diagnostic_only", search=fit)
        return pair, np.stack(images), model, diag


@contextmanager
def open_tiles(local, *, pids=PRIMARY, radius_m=None, context_m=0, shared=None, line_mode="local"):
    """Supply the repository's local/ folder. Use shared=... for a separate code root."""
    if tuple(pids) != PRIMARY or line_mode not in ("local", "raw") or context_m != 0:
        raise ValueError("fixed 2011 order, zero extra context and local/raw only")
    if radius_m is not None and not math.isfinite(radius_m):
        raise ValueError("invalid radius")
    with session(local, shared) as ctx:
        reader = _Reader(ctx, line_mode, radius_m)
        try:
            yield reader
        finally:
            reader._img.clear()
            reader._cams = None
