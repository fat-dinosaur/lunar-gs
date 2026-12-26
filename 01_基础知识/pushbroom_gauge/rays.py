"""Ray geometry for synthetic points generated only near registered A11 centres."""
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from numpy.linalg import norm
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORBIT = ROOT / "04_月球数据/orbit"
CENTRES = ROOT / "04_月球数据/tiles/centres.csv"
sys.path.insert(0, str(ORBIT))
import pushbroom as pb  # noqa: E402

PIDS = ("M150361817RC", "M150368601RC", "M1129340193RC", "M1129347305RC")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sources(cache):
    with (ORBIT/"kernels.csv").open(encoding="utf8", newline="") as f:
        keys = {}
        for row in csv.DictReader(f):
            if row["solution"] not in ("both", "grail"):
                continue
            path = cache/row["filename"]
            with path.open("rb") as binary:
                value = hashlib.file_digest(binary, "sha256").hexdigest()
            if value != row["sha256"] or path.stat().st_size != int(row["bytes"]):
                raise ValueError(f"invalid kernel {path.name}")
            keys[path.name] = value
    files = [CENTRES, ORBIT/"pushbroom.py", ORBIT/"scenes.csv", ORBIT/"kernels.csv",
             HERE/"protocol.md", *sorted(HERE.glob("*.py"))]
    return {"kernel_bytes": keys,
            "text_lf": {p.relative_to(ROOT).as_posix(): digest(p) for p in files}}


def centres():
    with CENTRES.open(encoding="utf8", newline="") as f:
        ids = list(csv.DictReader(f))
    assert [row["id"] for row in ids] == [f"g{i:02d}" for i in range(1, 26)]
    for row in ids:
        lon, lat = float(row["lon_deg"]), float(row["lat_deg"])
        centre = pb.geocentric(lat, lon, float(row["radius_m"]))
        assert norm(centre-pb.LRRR) < 182
        up = centre/norm(centre)
        east = np.array([-np.sin(np.radians(lon)), np.cos(np.radians(lon)), 0.])
        yield row["id"], centre, np.stack([east, np.cross(east, up), up], axis=1)


def edges(cam, line, step):
    # Actual ephemeris times, not requested line numbers, remove rounding bias.
    left, right = line-step, line+step
    a, u = cam.pose(left)
    b, v = cam.pose(right)
    la = (cam.et(left)-cam.et0)/cam.period
    lb = (cam.et(right)-cam.et0)/cam.period
    return a, u, b, v, la, lb


def project(cam, world, step):
    guess = cam.project(world)
    a, u, b, v, la, lb = edges(cam, guess[1], step)
    x, y = u.T@(world-a), v.T@(world-b)
    assert x[0]*y[0] <= 0
    weight = x[0]/(x[0]-y[0])
    _, sy, depth = x + weight*(y-x)
    assert depth > 0
    focal = cam.f*sy/depth
    detected = 2*focal/(1+np.sqrt(1-4*cam.k*focal*focal))
    pixel = np.array([detected/cam.pitch+cam.bore-1, la+weight*(lb-la)])
    if not cam.inside(*pixel):
        raise ValueError(f"outside {cam.pid}")
    return pixel


def pose(cam, lines, centre, axes, step):
    pos, rot = [], []
    for line in lines:
        a, u, b, v, la, lb = edges(cam, line, step)
        fraction = (line-la)/(lb-la)
        assert 0 <= fraction <= 1
        pos.append((a+fraction*(b-a)-centre)@axes)
        rot.append(axes.T@(u+fraction*(v-u)))
    left, _, right = np.linalg.svd(rot)
    return np.array(pos), left@right


def disk(full):
    angle = np.arange(16)*np.pi/8
    rings = [4, 8, 12, 16] if full else [16]
    pos = np.vstack(([0., 0.], *[r*np.c_[np.cos(angle), np.sin(angle)] for r in rings]))
    z = 2*(np.sum(pos**2, axis=1)/256-1)
    ell = np.zeros((3, len(pos)))
    ell[:, 0] = -1.
    ell[0, -16:] = 1/16
    ell[1, [-16, -8]] = .5
    ell[2, [-12, -4]] = .5
    np.testing.assert_allclose(ell @ np.c_[np.ones(len(z)), pos], 0., atol=1e-12)
    return pos, z, ell


class Model:
    def __init__(self, camera, centre, axes, step=.03, spacing=.5):
        self.cam, self.centre, self.axes, self.step = camera, centre, axes, step
        self.origin = project(camera, centre, step)
        corners = [project(camera, centre+s*axis, step)
                   for axis in axes.T[:2] for s in (-spacing, spacing)]
        self.B = (np.array(corners)[1::2]-np.array(corners)[::2]).T/(2*spacing)
        c, r = self.at(self.origin[None])
        self.k = -r[0, :2]/r[0, 2]
        self.distance = norm(c[0])
        self.period = camera.period
        self.fov_urad = 1e6*abs(camera.pitch)/camera.f

    def at(self, uv, time_s=0., pos_s=None, rotation=None, offset=None):
        t = uv[:, 1]+time_s/self.cam.period
        if not all(self.cam.inside(a, b) for a, b in zip(uv[:, 0], t, strict=True)):
            raise ValueError("pixel outside sensor")
        c, r = pose(self.cam, t, self.centre, self.axes, self.step)
        if pos_s is not None:
            c, _ = pose(self.cam, uv[:, 1]+pos_s/self.cam.period,
                        self.centre, self.axes, self.step)
        return inverse(self.cam, c, r, uv[:, 0], rotation, offset)


def inverse(cam, centre, rotation, sample, perturb=None, offset=None):
    if perturb is not None:
        rotation = rotation @ Rotation.from_rotvec(perturb).as_matrix()
    if offset is not None:
        centre = centre+offset
    y = cam.pitch*(sample+1-cam.bore)
    y = y/(1+cam.k*y*y)
    ray = rotation[:, :, 1]*y[:, None] + rotation[:, :, 2]*cam.f
    assert np.all(ray[:, 2] < 0)
    return centre, ray/ray[:, 2:]


class Observed:
    def __init__(self, model, uv):
        self.model = model
        self.uv = uv
        self.local_t = (uv[:, 1]-uv[0, 1])*model.period
        self.c, self.r = pose(model.cam, uv[:, 1], model.centre, model.axes, model.step)
        self.nominal = self.adjust()

    def adjust(self, rotation=None, shift=None, col=0.):
        return inverse(self.model.cam, self.c, self.r, self.uv[:, 0]+col, rotation, shift)

    def timed(self, position, attitude):
        return self.model.at(self.uv, time_s=attitude,
                             pos_s=position if position != attitude else None)

    def pixels(self, movement):
        return self.model.at(self.uv+movement)


def intercept(pair, z):
    c, slope = pair
    return c[:, :2]+(z-c[:, 2])[:, None]*slope[:, :2]


def observe(models, full=True):
    x, z, ell = disk(full)
    ref = models[0]
    obs = [Observed(ref, ref.origin + x@ref.B.T)]
    local = np.c_[intercept(obs[0].nominal, z), z]
    assert max(norm(local[:, :2], axis=1)) < 17.
    world = ref.centre + local@ref.axes.T
    for model in models[1:]:
        obs.append(Observed(model, np.array([project(model.cam, p, model.step) for p in world])))
    return obs, x, z, ell


def solve(rays, x, z, ell, delta=.02, profiles=False):
    """Exact minimum horizontal closure in local metres, not pixel residuals."""
    slopes = np.array([r[:, :2] for _, r in rays])
    positions = np.array([intercept(pair, z) for pair in rays])
    d, w = slopes[0]-slopes[1:], positions[0]-positions[1:]
    den = np.sum(d*d, axis=(0, 2))
    assert np.min(den) > .01
    h = -np.sum(d*w, axis=(0, 2))/den
    rem = w + d*h[:, None]
    delta_fit = ell@h
    unrestricted = norm(rem)
    budget = np.sum(ell[0]**2/den)
    exact = np.hypot(unrestricted, (delta-delta_fit[0])/np.sqrt(budget))
    forced = h + (delta-delta_fit[0])*(ell[0]/den)/budget
    np.testing.assert_allclose(norm(w+d*forced[:, None]), exact, atol=1e-11, rtol=0)
    ramp = np.c_[np.ones_like(z), x]
    rhs = h-z*delta/(ell[0]@z)
    plane = np.linalg.lstsq(ramp*np.sqrt(den[:, None]), rhs*np.sqrt(den), rcond=None)[0]
    scaled = h - rhs + ramp@plane
    np.testing.assert_allclose(ell@scaled, delta, atol=1e-10, rtol=0)
    scale_cost = norm(w+d*scaled[:, None])
    if profiles:
        return forced, scaled
    count = np.sqrt(len(z)*(len(rays)-1))
    return dict(depth_changes_m=delta_fit, mean_height_change_m=np.mean(h),
                max_abs_height_m=max(abs(z+h)), rms_best_m=unrestricted/count,
                rms_target_m=exact/count, rms_similar_m=scale_cost/count,
                rms_forced_shape_excess_m=norm(d*(scaled-h)[:, None])/count,
                forced_max_abs_height_m=max(abs(z+forced)),
                best_max_gap_m=norm(rem, axis=2).max())
