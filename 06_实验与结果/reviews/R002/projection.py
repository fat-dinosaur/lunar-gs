"""E002 only. No project camera/fit code imports. ESU distances are metres."""
from contextlib import contextmanager
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[3]
REV = "e26121916412ad18056de73a7923a431245950cc"
P = "06_实验与结果/protocols/"
C = "01_基础知识/affine_a11/"
O = "04_月球数据/orbit/"
IDS = "M150361817RC", "M150368601RC"
MOON = "MOON_ME_DE421"


def check(ok, name):
    if not ok:
        raise ValueError(name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(name):
    return subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT)


def camera_rows(name):
    return list(csv.DictReader(StringIO(source(O+name).decode("utf8"))))


def header(data):
    fields = {}
    for line in data.decode("ascii").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key.strip()] = value.strip().strip('"')
    return fields


def guard(lon, lat):
    """All support must be safely interior to LM development. No holdout value is needed."""
    check(np.all((lon > 23.46) & (lon < 23.48) & (lat > .66) & (lat < .68)), "outside LRRR")


class Pair:
    def __init__(self, cfg, model):
        check(tuple(cfg["pids"]) == IDS and cfg["n"] == 64 and cfg["gsd_m"] == .6
              and cfg["margin_px"] == 12 and cfg["stereo"]["max_abs_m"] == 12, "wrong experiment")
        self.R = cfg["radius_m"]
        self.o = np.array([1591747.845, 691222.345, 20397.830])
        self.r = np.linalg.norm(self.o)
        up = self.o/self.r
        east = np.cross([0, 0, 1], up)
        east /= np.linalg.norm(east)
        self.T = np.stack((east, np.cross(east, up), up), axis=1)
        self.lon, self.lat = np.degrees([np.arctan2(up[1], up[0]), np.arcsin(up[2])])
        # +/-0.004 deg encloses an approximately 121 m half-width near LRRR.
        guard(self.lon+np.array([-.004, .004]), self.lat+np.array([-.004, .004]))
        roles = json.loads(source(P+"A11_holdout.json"))["regions"]
        allowed = [row for row in roles if row["name"] == "LM" and row["role"] == "development"]
        check(len(allowed) == 1, "missing LM role")
        for row in roles:
            x, y = row["lon"], row["lat"]
            if row["role"] == "development":
                continue
            check(x[1] < 23.46 or x[0] > 23.48 or y[1] < .66 or y[0] > .68, "protected area")
        check(allowed[0]["lon"][0] <= 23.46 < 23.48 <= allowed[0]["lon"][1] and
              allowed[0]["lat"][0] <= .66 < .68 <= allowed[0]["lat"][1], "unknown LM bounds")
        np.testing.assert_allclose(self.T, model["axes"], atol=2e-15, rtol=0)
        np.testing.assert_array_equal(self.o, model["origin_m"])
        self.b, self.A = (np.array([model["cameras"][pid][key] for pid in IDS]) for key in ("b", "A"))
        # Null space of each 2x3 camera, oriented toward the satellite and rescaled to dU=1.
        rays = np.cross(self.A[:, 0], self.A[:, 1])
        self.rays = rays/rays[:, 2:]
        r = self.rays[:, :2]
        dx = r[0]-r[1]
        self.baseline = np.linalg.norm(dx)
        self.e = dx/self.baseline
        self.f = np.array([-self.e[1], self.e[0]])
        self.shear = -r[0] @ self.f
        self.ang = np.arctan(r @ self.e)
        self.dc, self.ds = np.cos(self.ang), np.sin(self.ang)
        self.n, self.g, self.m = cfg["n"], cfg["gsd_m"], cfg["margin_px"]
        self.mid = (self.n-1)/2
        self.y, self.x = (np.indices((self.n, self.n))-self.mid)*self.g
        self.sl = np.s_[self.m:-self.m, self.m:-self.m]

    def frame(self, x, y, z):
        x, y, z = np.broadcast_arrays(x, y, z)
        xy = x[..., None]*self.e+(y-self.shear*z)[..., None]*self.f
        return np.concatenate((xy, z[..., None]), axis=-1)

    def warp(self, i, x, y):
        """Back to native sample,line from rectified offsets in metres."""
        return self.b[i]+self.frame(x/self.dc[i], y, 0) @ self.A[i].T

    def diagnose(self, record):
        np.testing.assert_allclose(record["angles_deg"], np.degrees(self.ang), atol=1e-11, rtol=0)
        np.testing.assert_allclose(record["basis"], [self.e, self.f], atol=1e-13, rtol=0)
        np.testing.assert_allclose(record["shear"], self.shear, atol=1e-13, rtol=0)
        unit = self.rays/np.linalg.norm(self.rays, axis=1)[:, None]
        return dict(center_lon_lat_deg=[self.lon, self.lat], anchor_height_m=self.r-self.R,
                    det_esu=np.linalg.det(self.T), null_rays=self.rays, e=self.e, f=self.f,
                    angles_deg=np.degrees(self.ang), shear=self.shear,
                    three_d_angle_deg=np.degrees(np.arccos(unit[0]@unit[1])),
                    differential_ground_m_per_m=self.baseline,
                    shear_max_at_12m_px=12*abs(self.shear)/self.g,
                    one_native_col_abs_dz_m=[abs(self.e @ np.linalg.inv(a[:, :2])[:, 0])/self.baseline
                                              for a in self.A])


def stretch(values, bounds):
    return np.clip(.1 + .8*(values-bounds[0])/(bounds[1]-bounds[0]), 0, 1)


class View:
    def __init__(self, folder, pair, i, record):
        pid = IDS[i]
        first = (19244, 21184)[i]
        label = (folder/(pid+".lbl")).read_bytes()
        scene = next(t for t in camera_rows("scenes.csv") if t["PRODUCT_ID"] == pid)
        check(sha(label) == scene["label_sha256"], "camera label")
        self.meta = header(label)
        check(self.meta["SAMPLE_TYPE"] == "LSB_INTEGER" and self.meta["SAMPLE_BITS"] == "16"
              and self.meta["LINE_SAMPLES"] == "5064" and self.meta["CROSSTRACK_SUMMING"] == "1",
              "CDR format")
        data = (folder/f"{pid}.{first}.512.raw").read_bytes()
        check(sha(data) == record["strip_sha256"], "strip identity")
        # Only evaluate the LRRR source footprint and its 18-pixel spline context.
        pos = pair.warp(i, pair.x, pair.y)
        low = np.floor(pos.min((0, 1))).astype(int)-18
        high = np.ceil(pos.max((0, 1))).astype(int)+18
        bounds = np.array([[u, v] for u in [low[0], high[0]] for v in [low[1], high[1]]])
        delta = (bounds-pair.b[i]) @ np.linalg.inv(pair.A[i, :, :2]).T
        self.radius = max(np.linalg.norm(delta+z*pair.rays[i, :2], axis=1).max() for z in (-12, 12))
        check(self.radius < 80, "context outside guard")
        self.low = low
        dn = np.frombuffer(data, dtype="<i2").reshape(512, 5064)
        dn = dn[low[1]-first:high[1]+1-first, low[0]:high[0]+1]
        check(dn.shape == tuple((high-low+1)[::-1]) and dn.min() >= int(self.meta["VALID_MINIMUM"]),
              "incomplete or invalid raw support")
        self.raw = (dn.astype("f4")*float(self.meta["SCALING_FACTOR"])).astype(float)
        im = self.sample(pos)
        self.levels = np.quantile(im, [.02, .98])
        np.testing.assert_allclose(self.levels, [record["low_iof"], record["high_iof"]], atol=1e-12, rtol=0)
        self.image = stretch(im, self.levels).astype("f4")
        self.clipped = np.mean((self.image == 0) | (self.image == 1))
        check(self.clipped == record["fraction_clipped"], "clipping rate")
        self.digests = [sha(label), sha(data)]
        self.window = [low, high]

    def sample(self, sl):
        indices = np.moveaxis(sl-self.low, -1, 0)[::-1]
        check(np.all(indices >= 1) and np.all(indices[0] < len(self.raw)-1)
              and np.all(indices[1] < self.raw.shape[1]-1), "native interpolation bounds")
        return map_coordinates(self.raw, indices, order=3, mode="mirror")


@contextmanager
def trajectory(sp, folder):
    check(sp.ktotal("ALL") == 0, "SPICE pool occupied")
    names = []
    try:
        for row in camera_rows("kernels.csv"):
            name = row["filename"]
            if row["solution"] == "regular" or ("2013" in name and row["type"] == "ck") or "es_10" in name:
                continue
            path = folder/name
            with path.open("rb") as f:
                check(hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"], name)
            sp.furnsh(os.path.relpath(path))
            names.append(name)
        yield names
    finally:
        sp.kclear()


class Exact:
    """Native rolling time model from the IMGs and kernels, independent of the affine coefficients."""
    def __init__(self, sp, view):
        self.sp = sp
        self.step = (1+sp.gdpool("INS-85610_MULTIPLI_LINE_ERROR", 0, 1)[0]) * (
            .001*float(view.meta["LINE_EXPOSURE_DURATION"].split()[0]))
        check(sp.gdpool("INS-85610_ADDITIVE_LINE_ERROR", 0, 1)[0] ==
              sp.gdpool("INS-85610_CONSTANT_TIME_OFFSET", 0, 1)[0] == 0, "time offsets")
        t = sp.sct2e(-85, sp.scencd(-85, view.meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"]))
        self.start = t+(sp.gdpool("INS-85610_ADDITIONAL_PREROLL", 0, 1)[0]+.5)*self.step
        self.guess = view.low[1]+len(view.raw)/2
        self.f = sp.gdpool("INS-85610_FOCAL_LENGTH", 0, 1)[0]
        self.b = sp.gdpool("INS-85610_BORESIGHT_SAMPLE", 0, 1)[0]-1.
        self.pitch = sp.gdpool("INS-85610_TRANSY", 0, 3)[1]
        self.k = sp.gdpool("INS-85610_OD_K", 0, 1)[0]

    def pose(self, line):
        t = self.start+line*self.step
        return (1000*self.sp.spkgeo(-85, t, MOON, 301)[0][:3],
                self.sp.pxform(MOON, "LRO_LROCNACR", t))

    def project(self, point):
        def detector(line):
            center, rot = self.pose(line)
            return rot @ (point-center)
        l = brentq(lambda line: detector(line)[0], self.guess-100, self.guess+100, xtol=2e-5)
        x, y, z = detector(l)
        check(z > 0 and abs(x) < 2e-4, "time root")
        u = y*self.f/z
        v = u
        for _ in range(7):
            v = u*(1+self.k*v*v)
        return self.b+v/self.pitch, l

    def batch(self, esu, pair):
        return np.array([self.project(p) for p in pair.o+esu @ pair.T.T])


def validate(pair, cams):
    """Cross-check around the entire reconstructed patch, not just the origin."""
    x, y, z = np.array(np.meshgrid(np.linspace(-18.9, 18.9, 9), np.linspace(-18.9, 18.9, 9),
                                    [-12., -6., 0., 6., 12.])).reshape(3, -1)
    points = pair.frame(x, y, z)
    err, identity, ray, envelope = [], [], [], []
    for i, cam in enumerate(cams):
        sl = cam.batch(points, pair)
        affine = pair.b[i]+points @ pair.A[i].T
        identity.append(np.max(abs(affine-pair.warp(i, pair.dc[i]*x-pair.ds[i]*z, y))))
        err.append(sl-affine)
        # Different question: all rectified image rays, including displaced points beyond the fitted square.
        shell = pair.frame((x+pair.ds[i]*z)/pair.dc[i], y, z)
        norms = np.linalg.norm(shell[:, :2], axis=1)
        drift = cam.batch(shell, pair)-(pair.b[i]+shell @ pair.A[i].T)
        envelope.append(dict(on_plane_m=norms[z == 0].max(), full_m=norms.max(),
                             n_beyond_32=(norms > 32).sum(), max_norm_px=np.linalg.norm(drift, axis=1).max()))
        center = cam.pose(cam.project(pair.o)[1])[0]
        ray.append((center-pair.o)/np.linalg.norm(center-pair.o))
    dz = np.vstack(err).reshape(2, len(x), 2).transpose(1, 0, 2).reshape(len(x), 4) @ np.linalg.pinv(
        np.vstack(pair.A)).T[:, 2]
    mx = np.linalg.norm(err, axis=-1).max(axis=1)
    check(np.max(mx)*1.25 <= .1 and np.max(abs(dz))*1.25 <= .1, "E002 camera tolerance")
    return dict(n=len(x), max_identity_px=identity, max_norm_px=mx, max_abs_dz_m=np.max(abs(dz)),
                period_s=[cam.step for cam in cams], image_ray_envelope=envelope,
                spice_angle_deg=np.degrees(np.arccos(ray[0] @ ray[1])))
