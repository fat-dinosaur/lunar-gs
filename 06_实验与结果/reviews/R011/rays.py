"""R011. Pushbroom geometry only. No project imports, image files, altimetry or DTM."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ME = "MOON_ME_DE421"
R = 1737400.
MID = R-1900.
LIMITS = (R-2100., R-1700.)
RADII = (*LIMITS, MID)
WEST = (23.37, 23.385, .31, 1.24)
SOUTH = (23.39, 23.51, .42, .52)


def ensure(condition, msg):
    if not condition:
        raise ValueError(msg)


@contextmanager
def kernels(sp, folder, inventory):
    names = []
    ensure(not sp.ktotal("ALL"), "nonempty kernel pool")
    try:
        for row in inventory:
            name = row["filename"]
            if row["solution"] == "regular" or "es_10" in name or ("2013" in name and row["type"] == "ck"):
                continue
            ensure(Path(name).name == name, "kernel name")
            path = folder/name
            with path.open("rb") as f:
                ensure(hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"], name)
            sp.furnsh(os.path.relpath(path))
            names.append(name)
        ensure(len(names) == 13, "unexpected 2011 kernel set")
        yield names
    finally:
        Camera.pose.cache_clear()
        sp.kclear()


def unit(a):
    return a/np.linalg.norm(a, axis=-1, keepdims=True)


def sphere(c, d, radius):
    """Near positive root, rationalized. Distances in m."""
    c2 = (c*c).sum(-1)-radius**2
    toward = -(c*d).sum(-1)
    disc = toward**2-c2
    ensure((disc > 0).all() and (toward > 0).all() and (c2 > 0).all(), "not a near intercept")
    return c+(c2/(toward+np.sqrt(disc)))[..., None]*d


def ll(points):
    x, y, z = points.T
    return np.degrees([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))])


def extent(points, guard=0.):
    lon, lat = ll(points.reshape(-1, 3))
    alpha = guard/LIMITS[0]
    north = math.degrees(alpha)
    east = math.degrees(math.asin(math.sin(alpha)/math.cos(math.radians(abs(lat).max()))))
    return np.array([lon.min()-east, lon.max()+east, lat.min()-north, lat.max()+north])


def within(box, region):
    w, e, s, n = region
    return w < box[0] <= box[1] < e and s < box[2] <= box[3] < n


class Site:
    def __init__(self, lon, lat):
        l, p = np.radians([lon, lat])
        self.lon, self.lat = lon, lat
        self.scale = MID*math.pi/180*math.cos(p)
        self.up = np.array([math.cos(l)*math.cos(p), math.sin(l)*math.cos(p), math.sin(p)])
        self.east = np.array([-math.sin(l), math.cos(l), 0.])
        self.north = np.cross(self.up, self.east)

    def width(self, box):
        return (box[1]-box[0])*self.scale

    def nodes(self, half):
        offsets = np.array([-half, 0., half])[:, None]
        horizontal = (self.east*offsets)[:, None, :]+self.north*offsets
        directions = unit(self.up*MID+horizontal.reshape(-1, 3))
        return directions*np.array(RADII)[:, None, None]


class Camera:
    def __init__(self, sp, record, line_shift):
        self.sp = sp
        pid = record["PRODUCT_ID"]
        left = pid.endswith("LC")
        self.frame = "LRO_LROCNACL" if left else "LRO_LROCNACR"
        self.valid = (40, 5040) if left else (24, 5024)
        self.nl = int(record["LINES"])
        self.shift = line_shift
        prefix = f"INS{sp.namfrm(self.frame)}_"

        def read(item, index=0):
            return float(sp.gdpool(prefix+item, index, 1)[0])

        self.k, self.f = read("OD_K"), read("FOCAL_LENGTH")
        self.pitch, self.axis = read("TRANSY", 1), read("BORESIGHT_SAMPLE")-1.
        self.dt = float(record["LINE_EXPOSURE_DURATION"].split()[0])*1e-3*(1+read("MULTIPLI_LINE_ERROR"))
        t = sp.sct2e(-85, sp.scencd(-85, record["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"]))
        ensure(read("ADDITIVE_LINE_ERROR") == read("CONSTANT_TIME_OFFSET") == 0, "extra timing")
        self.start = t+self.dt*(read("ADDITIONAL_PREROLL")+.5)

    @lru_cache(maxsize=4096)
    def pose(self, line):
        t = self.start+line*self.dt
        center = 1000*self.sp.spkgeo(-85, t, ME, 301)[0][:3]
        return center, self.sp.pxform(ME, self.frame, t)

    def locate(self, p):
        def scan_error(line):
            center, rot = self.pose(line)
            delta = p-center
            return (rot[0]@delta)/(rot[2]@delta)

        line = brentq(scan_error, -.25, self.nl-.75, xtol=5.e-7)
        center, rot = self.pose(line)
        across, along, front = rot @ (p-center)
        ensure(abs(across) < .0002 and front > 0, "scan root")
        ideal = along*self.f/front
        distorted = ideal
        for _ in range(9):
            distorted = ideal*(1+self.k*distorted**2)
        ensure(abs(distorted/(1+self.k*distorted**2)-ideal) < 1e-10, "optics")
        return self.axis+distorted/self.pitch, line

    def project(self, points):
        return np.array([self.locate(p) for p in points.reshape(-1, 3)])

    def trace(self, sample, line):
        """Sample/line grids in the nominal sensor frame; paired arrays or a Cartesian product."""
        sample, line = np.broadcast_arrays(sample, line)
        unique, index = np.unique(line.ravel(), return_inverse=True)
        pos, rot = [np.stack(v) for v in zip(*(self.pose(float(x)) for x in unique))]
        y = self.pitch*(sample.ravel()-self.axis)
        tangent = y/((1+self.k*y*y)*self.f)
        direction = unit(rot[index, 2]+tangent[:, None]*rot[index, 1])
        return np.array([sphere(pos[index], direction, r) for r in LIMITS])

    def rectangle(self, uv, guard, region):
        """Replay the finite E005 rectangle test, not an assertion of continuous support."""
        a, b = np.floor(uv.min(0)).astype(int)-4
        c, d = np.ceil(uv.max(0)).astype(int)+4  # inclusive last pixel
        bottom, top = min(b, b+self.shift), max(d, d+self.shift)
        if a < self.valid[0] or c >= self.valid[1] or bottom < 0 or top >= self.nl:
            return "science_frame", None, None
        samples = np.linspace(a-.5, np.nextafter(c+.5, -np.inf), 5)
        lines = np.arange(2*bottom-1, 2*top+2)*.5
        lines[-1] = np.nextafter(lines[-1], -np.inf)
        points = self.trace(samples, lines[:, None])
        box = extent(points, guard+1)
        return "ok" if within(box, region) else "window_split", box, extent(points)


def physical(cam, site, prior):
    """Fixed full envelopes only. Endpoint witnesses, with no observed altitudes."""
    anchors = np.array([site.up*r for r in RADII])
    uv = cam.project(anchors)
    rays = cam.trace(*uv.T)
    # Independent direct line-of-sight calculation, before the inverse optics.
    c = np.array([cam.pose(l)[0] for l in uv[:, 1]])
    analytic = np.array([sphere(c, unit(anchors-c), r) for r in LIMITS])
    miss = np.linalg.norm(analytic-rays, axis=-1).max()
    ensure(miss < .001, "physical/optical ray mismatch")
    point = extent(analytic[:, :2])
    cent = extent(analytic[:, 2])
    # A generous discrete counterfactual: any one of the four neighbours per endpoint.
    # Even choosing each neighbour independently cannot make their union smaller than this bound.
    tiles = []
    for sample, line in uv[:2]:
        s, t = math.floor(sample), math.floor(line)
        ensure(cam.valid[0] <= s < s+1 < cam.valid[1] and 0 < t < cam.nl-1-cam.shift, "endpoint stencil")
        hits = cam.trace(np.array([s, s+1]), np.array([[t], [t+1]]))
        tiles.append(ll(hits.reshape(-1, 3))[0].reshape(2, 4))
    span = min(np.ptp(np.r_[tiles[0][:, i], tiles[1][:, j]]) for i in range(4) for j in range(4))
    # A spherical 50 m guard gives at least this much width even at the equator.
    guarded_floor = (span+2*math.degrees(50./LIMITS[0]))*site.scale
    # Check all 201 heights in the frozen coarse search, without ever reading pixel intensities.
    u = cam.project(site.up*np.arange(LIMITS[0], LIMITS[1]+1, 2)[:, None])
    coarse = extent(cam.trace(*u.T))
    # Add only spatial extents of the projected nodes, then integer/row context and guards.
    square = extent(cam.trace(*cam.project(site.nodes(10.)).T))
    padded_uv = cam.project(site.nodes(42.))
    padded = extent(cam.trace(*padded_uv.T))
    result, expanded, raw = cam.rectangle(padded_uv, 50., WEST)
    ensure(result == "window_split", "second LC envelope changed")
    lo, hi = (point[:2]-site.lon)*site.scale
    return dict(prior=bool(prior), strip_m=site.width(WEST), nominal_ray_m=site.width(cent),
                endpoint_ray_m=[site.width(extent(analytic[:, j])) for j in range(2)],
                west_reach_m=-lo, east_reach_m=hi, endpoint_union_m=site.width(point),
                geographic_point_fit=bool(within(point, WEST)),
                point_plus_policy_m=site.width(extent(analytic[:, :2], 50.)),
                discrete_lower_m=span*site.scale, discrete_guarded_lower_m=guarded_floor,
                all_coarse_centers_m=site.width(coarse),
                block_nodes_m=site.width(square), geographic_block_fit=bool(within(square, WEST)),
                padded_nodes_m=site.width(padded),
                native_rectangle_m=site.width(raw), e005_rectangle_m=site.width(expanded),
                ray_agreement_m=miss)
