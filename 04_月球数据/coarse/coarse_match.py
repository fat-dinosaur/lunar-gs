"""Ground patch sweep with time-dependent detector rows. No ephemeris shortcuts."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

P = json.loads(Path(__file__).with_name("plan.json").read_text(encoding="utf-8"))
R = P["ref_m"]
START = P["start_m"]
LOW, HIGH = P["bounds_m"]
OFF = np.arange(-16, 17)*.6
S, E = np.meshgrid(OFF, OFF, indexing="ij")


class Reject(ValueError):
    def __init__(self, code, **details):
        self.code, self.details = code, details
        super().__init__(code)


class Projector:
    """For integer line l, x_l(P)=0 is that row's scanning plane.

    Transform a metric ground square into each real line's focal frame.
    Interpolate the zero crossing only between adjacent detector rows.
    """
    def __init__(self, view, axes):
        self.view, self.axes = view, axes
        self.cam = view["cam"]
        self.left, raw_top = view["rect"][:2]
        self.top = raw_top-view["line_bias"]
        self.p0 = axes[:, 2]*(R+START)
        centers, rot = view["poses"]
        base = np.einsum("ni,nij->nj", self.p0-centers, rot)
        self.m = np.concatenate([base[:, None, :], axes.T @ rot], axis=1)
        self.max_px = 0.
        self.calls = 0

    def _uv(self, dz):
        # x,y,z are measured in the instantaneous camera frame, not ESU.
        def value(j, k):
            c = self.m[:, :, k]
            return c[j, 0] + c[j, 1]*E + c[j, 2]*S + c[j, 3]*dz

        last = len(self.m)-1
        first_x = value(0, 0)
        t = first_x*last/(first_x-value(last, 0))
        if not (np.isfinite(t).all() and t.min() >= 0 and t.max() < last):
            raise Reject("line_support")
        for _ in range(2):
            j = np.floor(t).astype(int)
            if j.min() < 0 or j.max() >= last:
                raise Reject("line_support")
            a = value(j, 0)
            w = a/(a-value(j+1, 0))
            t = j+w
        if not (np.isfinite(w).all() and w.min() >= -1.e-7 and w.max() <= 1+1.e-7):
            raise Reject("line_root")
        y, z = ((1-w)*value(j, k)+w*value(j+1, k) for k in (1, 2))
        c = self.cam
        yu = c.f*y/z
        disc = 1-4*c.k*yu**2
        if np.any(z <= 0) or np.any(disc <= 0):
            raise Reject("focal_geometry")
        u = 2*yu/(1+np.sqrt(disc))/c.pitch+c.bore-1-self.left
        if not (np.isfinite(u).all() and u.min() >= 0 and u.max() < self.view["dn_width"]-1):
            raise Reject("sample_support")
        return u, t

    def exact(self, h, e=0., s=0.):
        p = self.p0+self.axes @ [e, s, h-START]
        uv = self.cam.project(p)
        self.calls += 1
        if not self.cam.inside(*uv):
            raise Reject("outside_detector", pid=self.cam.pid)
        return np.array(uv)-[self.left, self.top]

    def patches(self, heights, level):
        out = []
        image = self.view["layers"][level]
        for begin in range(0, len(heights), 32):
            h = heights[begin:begin+32]
            u, v = self._uv((h-START)[:, None, None])
            exact = np.array([self.exact(z) for z in h])
            err = np.hypot(u[:, 16, 16]-exact[:, 0], v[:, 16, 16]-exact[:, 1])
            self.max_px = max(self.max_px, float(err.max()))
            if not self.max_px <= P["max_project_px"]:
                raise Reject("row_interpolation", error_px=self.max_px)
            # Keep the exact centre and interpolate only relative patch offsets.
            u += (exact[:, 0]-u[:, 16, 16])[:, None, None]
            v += (exact[:, 1]-v[:, 16, 16])[:, None, None]
            out.append(map_coordinates(image, (v, u), order=1, mode="constant", cval=np.nan))
        a = np.concatenate(out).astype(float)
        if not np.isfinite(a).all():
            raise Reject("invalid_support")
        return a.reshape(len(heights), -1)

    def check_corners(self, h):
        u, v = self._uv(np.asarray([h-START])[:, None, None])
        center = self.exact(h)
        for i in (0, 32):
            for j in (0, 32):
                xy = center + [u[0, i, j]-u[0, 16, 16], v[0, i, j]-v[0, 16, 16]]
                err = float(np.linalg.norm(xy-self.exact(h, OFF[j], OFF[i])))
                if not err <= P["max_project_px"]:
                    raise Reject("patch_projection", error_px=err)
                self.max_px = max(self.max_px, err)


def score(projectors, heights, level):
    a, b = [p.patches(heights, level) for p in projectors]
    features = []
    for x in (a, b):
        mean = x.mean(axis=1)
        x -= mean[:, None]
        sd = x.std(axis=1)
        features.append(np.divide(sd, mean, out=np.zeros_like(sd), where=mean > 0))
    norm = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
    z = np.divide((a*b).sum(axis=1), norm, out=np.full(len(a), -1.), where=norm > 0)
    return z, np.minimum(*features)


def rank_peaks(heights, scores):
    # Include endpoints. Equal scores use the frozen evaluation order.
    keep = []
    for j in np.argsort(-scores, kind="stable"):
        if all(abs(heights[j]-heights[k]) >= P["peak_separation_m"] for k in keep):
            keep.append(j)
        if len(keep) == P["peak_count"]:
            break
    return keep


def quality(h, peak, texture, margin, clipped):
    if not np.isfinite([h, peak, texture, margin]).all():
        return "nonfinite"
    if texture < P["min_texture_cv"]:
        return "low_texture"
    if not LOW+P["fine_half_range_m"] <= h <= HIGH-P["fine_half_range_m"]:
        return "height_edge"
    if clipped:
        return "refinement_edge"
    if peak < P["min_zncc"]:
        return "poor_correlation"
    if margin < P["min_peak_margin"]:
        return "ambiguous"
    return "ok"


def match(projectors):
    for p in projectors:
        for h in (START, LOW, HIGH):
            p.check_corners(h)
    width, step, _ = P["levels"][0]
    offsets = np.arange(step, width+step, step)
    hs = START+np.r_[0., np.column_stack((-offsets, offsets)).ravel()]
    if hs.min() != LOW or hs.max() != HIGH:
        raise RuntimeError("incomplete height envelope")
    vals, _ = score(projectors, hs, 0)
    seeds = rank_peaks(hs, vals)
    candidates = []
    count = len(hs)
    for index in seeds:
        centre = hs[index]
        clipped = False
        for level, (width, step, _) in enumerate(P["levels"][1:], start=1):
            m = round(width/step)
            heights = np.round(centre + np.arange(-m, m+1)*step, 6)
            heights = heights[(heights >= LOW) & (heights <= HIGH)]
            corr, cv = score(projectors, heights, level)
            count += len(heights)
            j = int(np.argmax(corr))
            clipped |= j in (0, len(heights)-1)
            centre = heights[j]
        candidates.append((float(corr[j]), float(centre), float(cv[j]), clipped))
    candidates.sort(key=lambda v: -v[0])
    best, h, texture, edge = candidates[0]
    other = next((v for v in candidates[1:] if abs(v[1]-h) >= P["peak_separation_m"]), None)
    margin = best-other[0] if other else 0.
    for p in projectors:
        p.check_corners(h)
    status = quality(h, best, texture, margin, edge)
    return dict(status=status, candidate_m=h, zncc=best, min_cv=texture, margin=margin,
                runner_m=other[1] if other else None, n_levels=count,
                max_project_px=max(p.max_px for p in projectors),
                exact_calls=sum(p.calls for p in projectors))
