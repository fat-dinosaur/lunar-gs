"""Public camera geometry only. Analytic synthetic radiances on an infinite plane."""
import csv
import io
import itertools
import math
import os
import subprocess
import types
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

HERE = Path(__file__).resolve().parent
REV = "e862d0397b17550f6b093d3a084b3b8a6c6eb2f7"
SOURCE = "05_算法代码/relief_update/relief_update.py"
META = {"E007": "04_月球数据/lalt_orbit/geometry_samples.csv",
        "E008": "04_月球数据/lunokhod_orbit/geometry_samples.csv"}
BLOBS = {SOURCE: "05a5a75e7dd404eb9c6610ec89a6b3e4b79511d1",
         META["E007"]: "2d9d51fc171a6d49158c0901dbfb0a58664b7cae",
         META["E008"]: "ccf2d52c6401deca88b6b6970bae770c544aaab6"}
PITCH = 2.
PRIMARY = np.random.default_rng(9071).uniform(0, 2*np.pi, (4, 3))
BAND = np.random.default_rng(9072).uniform(0, 2*np.pi, (4, 16))
PERIODS = (2, 2.25, 3, 4, 5, 6.5, 8, 12, 16, 24, 32)
DIRS = ("H", "V", "D", "T", "E007", "E008")


def frozen(path):
    def git(*args):
        return subprocess.check_output(("git", *args), cwd=HERE)
    obj = REV+":"+path
    if git("rev-parse", obj).decode().strip() != BLOBS[path]:
        raise ValueError("wrong Git blob")
    return git("cat-file", "blob", obj)


def original():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if (torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1):
        raise RuntimeError("CPU thread limit")
    module = types.ModuleType("frozen_relief_update")
    exec(compile(frozen(SOURCE), SOURCE, "exec"), module.__dict__)
    return module


def metadata():
    report = {}
    for direction, path in META.items():
        probes = ("overlap", *(f"E{x:+}S{y:+}" for x, y in itertools.product((-1024, 1024), repeat=2)))
        rows = [r for r in csv.DictReader(io.StringIO(frozen(path).decode("utf-8-sig")))
                if r["probe"] in probes and float(r["height_m"]) == 0]
        if len(rows) != 5 or {r["probe"] for r in rows} != set(probes):
            raise ValueError("reference sphere probes")
        if not all(r["ok1"] == r["ok2"] == "1" for r in rows):
            raise ValueError("invalid projection")
        coords = {r["probe"]: r for r in rows}
        signs = np.array(list(itertools.product((-1, 1), repeat=2)))
        views = []
        for i in ("1", "2"):
            xy = np.array([[float(coords[p][k+i]) for k in "sl"] for p in probes[1:]])
            j = xy.T @ signs / (4*1024.)
            b = np.array([float(coords["overlap"]["d"+k+i+"_dh"]) for k in "sl"])
            slope = np.linalg.solve(j, b)
            if np.linalg.det(j) >= 0 or not np.allclose(j @ slope, b, atol=1.e-14, rtol=0):
                raise ValueError("ES axes or derivative")
            views.append(dict(J_px_per_m=j.tolist(), b_px_per_m=b.tolist(), slope=slope.tolist()))
        d = np.subtract(views[1]["slope"], views[0]["slope"])
        report[direction] = dict(source=path, blob=BLOBS[path], views=views, d=d.tolist(),
                                 magnitude=float(np.linalg.norm(d)),
                                 east_to_south_deg=math.degrees(math.atan2(d[1], d[0])))
    return report


def bases(meta):
    vectors = {k: .8*np.asarray(v)/math.hypot(*v) for k, v in
               zip(DIRS[:4], ((1, 0), (0, 1), (1, 1), (2, 1)))}
    vectors.update({k: np.array(v["d"]) for k, v in meta.items()})
    return vectors


def grid(count):
    y, x = np.indices((count, count), dtype=float)-(count-1)*.5
    return np.stack((x, y), -1)


def region(x, n=24):
    r = (x.shape[-1]-n)//2
    return x[..., r:r+n, r:r+n]


def geometry(spec, vectors):
    d = vectors[spec["axis"]]
    e = d/np.linalg.norm(d)
    n = np.array([-e[1], e[0]])
    if spec["family"] == "normalized":
        d = .8*e
    return e, n, np.stack((-d/2, d/2))


def waves(spec):
    if spec["family"] == "period":
        return [1/spec["period"]], [1.], [spec["phase"]*np.pi/4]
    if spec["family"] == "band":
        return np.linspace(.05, .2, 16), np.full(16, 1/16), BAND[spec["phase"]]
    return [1/6.5, 1/9.5, 1/15.5], [.5, .3, .2], PRIMARY[spec["phase"]]


def radiance(spec, p, e, n):
    theta = math.radians(spec["tilt"])
    q = p @ (math.cos(theta)*n+math.sin(theta)*e)
    t = p @ e

    def filtered(z, freq, phase):
        omega = 2*math.pi*freq
        return math.exp(-.5*(spec["psf"]*omega)**2)*np.cos(omega*z+phase)

    along = .15*spec["signal"]*filtered(t, .125, .37)
    across = sum(w*filtered(q, f, phi) for f, w, phi in zip(*waves(spec)))
    return spec["gain"]*(.5+spec["amplitude"]*across+along)


def observations(spec, vectors):
    e, n, slopes = geometry(spec, vectors)
    p = grid(spec["n"])
    imgs = np.array([radiance(spec, p-s*spec["height"]/PITCH, e, n) for s in slopes])
    err = None
    if spec["signal"] == 0 and spec["tilt"] == 0:
        # u is unchanged by either view, hence this is an exact inverse, even for nonconstant h(u).
        h = .4*np.sin(2*np.pi*(p@n)/11)
        err = max(float(np.max(np.abs(imgs[i]-radiance(spec, p-sign*s*h[..., None]/PITCH, e, n))))
                  for sign in (-1, 1) for i, s in enumerate(slopes))
    if spec["mask"]:
        imgs[:, :5] = imgs[:, -5:] = imgs[:, :, :5] = imgs[:, :, -5:] = np.nan
    return imgs, slopes, err


def design():
    rows = []
    for axis in DIRS:
        def add(family, **kw):
            row = dict(axis=axis, family=family, phase=0, n=48, mask=False, psf=.6, amplitude=.15,
                       gain=1., period=0, tilt=0, signal=0, height=0., steps=40, solver="original", scale=1.)
            row.update(kw)
            rows.append(row)

        for j in range(4):
            add("main", phase=j)
            add("regularizer", phase=j, solver="regularizer")
            add("replica", phase=j, solver="replica")
            add("mass", phase=j, solver="mass")
            add("large", phase=j, n=80)
            add("mask", phase=j, mask=True)
            add("sharp", phase=j, psf=0.)
            add("band", phase=j)
            if axis in META:
                add("normalized", phase=j)
        for period, phase in itertools.product(PERIODS, range(3)):
            add("period", period=period, phase=phase)
        for a in (1.e-7, .015, .045, .30):
            add("amplitude", amplitude=a)
        for gain in (.25, 4.):
            add("gain", gain=gain)
        for angle in (1, 5, 15):
            add("tilt", tilt=angle)
        for steps in (0, 1, 5, 10, 20, 80, 160):
            add("iterations", steps=steps)
        for factor in (.25, .5, 1.5):
            add("rate", scale=factor, solver="replica")
        for h in (0., .4, -.4):
            for ratio in (0., .02, .1, .3, 1.):
                add("weak", signal=ratio, height=h)
            add("along_only", height=h, signal=1., amplitude=0.)
    return rows
