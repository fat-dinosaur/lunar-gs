"""Independent g13 scan projection. Only camera metadata, public kernels and PG01 coefficients."""

import os, sys, hashlib, subprocess, json, csv
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np
from numpy.linalg import norm
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
ROOT = TREE.parents[2] if TREE.parent.name == "worktrees" else TREE
ORBIT = ROOT / "04_月球数据/orbit"
CACHE = ROOT / "local/orbit"
PIN = "e263c019bc2735bc8338c6a83d54a32b64f66421"
PG = "01_基础知识/pushbroom_gauge"
PIDS = ("M150361817RC", "M150368601RC", "M1129340193RC", "M1129347305RC")
GROUPS = {"2011": (0, 1), "2013": (2, 3), "four": (0, 1, 2, 3)}
OMEGA = 12 * np.pi
SIGMA = np.diag(np.square([0.35, 0.45, 0.08]))


def inputs():
    evidence = json.loads(
        subprocess.check_output(["git", "-C", str(ROOT), "show", PIN + ":" + PG + "/evidence.json"])
    )
    expected = evidence["inputs"]
    for f in ("pushbroom.py", "scenes.csv", "kernels.csv"):
        digest = hashlib.sha256((ORBIT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert expected["text_lf"][f"04_月球数据/orbit/{f}"] == digest
    with (ORBIT / "kernels.csv").open(encoding="utf8") as fh:
        keys = [row["filename"] for row in csv.DictReader(fh) if row["solution"] in ("both", "grail")]
    assert len(keys) == 16 and set(keys) == set(expected["kernel_bytes"])
    for f in keys:
        assert Path(f).name == f
        with (CACHE / f).open("rb") as fh:
            assert hashlib.file_digest(fh, "sha256").hexdigest() == expected["kernel_bytes"][f]
    sys.path[:0] = [str(ORBIT), str(ROOT / "local/pkg/Lib/site-packages")]
    import pushbroom as pb

    assert Path(pb.__file__).resolve() == ORBIT / "pushbroom.py"
    return pb, {k: v["smooth"] for k, v in evidence["cases"].items()}


def at(a, x):
    return np.einsum("...ij,...j->...i", a, x)


def tr(a):
    return np.swapaxes(a, -2, -1)


def unit(a):
    return a / norm(a, axis=-1, keepdims=True)


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


class Scan:
    def __init__(self, cam, centre, E, step):
        self.cam = cam
        self.T = cam.period
        self.seed = cam.project(centre)[1]
        lines = self.seed + np.arange(-100, 100 + step, step)
        time = (np.array([cam.et(x) for x in lines]) - cam.et0) / self.T
        c, r = map(np.asarray, zip(*(cam.pose(x) for x in lines)))
        self.pos = CubicSpline(time, (c - centre) @ E, extrapolate=False)
        # E is east, south, up (left handed). Interpolate relative proper rotations.
        self.frame = E.T @ r[0]
        self.rot = RotationSpline(time, Rotation.from_matrix(r[0].T @ r))
        self.zero = self.project(np.zeros((1, 3)))[0]

    def pose(self, l, axis=None):
        assert np.all(abs(l - self.seed) < 99)
        A = self.frame @ self.rot(l).as_matrix()
        vel = self.rot(l, 1)
        if axis is not None:
            vec, phase = axis
            t = OMEGA * self.T * (l - phase)
            U = Rotation.from_rotvec(np.outer(np.cos(t) - 1, vec)).as_matrix()
            vel = at(tr(U), vel) + np.outer(-OMEGA * self.T * np.sin(t), vec)
            A = A @ U
        return self.pos(l), A, self.pos(l, 1), vel

    def project(self, pts, axis=None):
        l = np.full(len(pts), self.seed)
        for _ in range(6):
            c, A, cd, vel = self.pose(l, axis)
            x = at(tr(A), pts - c)
            dx = -np.cross(vel, x) - at(tr(A), cd)
            step = x[:, 0] / dx[:, 0]
            if abs(step).max() < 2e-10:
                break
            l = l - step
        assert abs(step).max() < 2e-10 and min(x[:, 2]) > 0
        p = self.cam
        y = p.f * x[:, 1] / x[:, 2]
        y = 2 * y / (1 + np.sqrt(1 - 4 * p.k * y * y))
        s = y / p.pitch + p.bore - 1
        assert all(p.inside(a, b) for a, b in zip(s, l))
        return np.column_stack((s, l))

    def bundle(self, uv, axis=None):
        p = self.cam
        s, l = uv.T
        a = p.pitch * (s + 1 - p.bore)
        y = a / (1 + p.k * a * a)
        dy = p.pitch * (1 - p.k * a * a) / (1 + p.k * a * a) ** 2
        u = unit(np.column_stack((np.zeros_like(s), y, np.full_like(s, p.f))))
        us = (np.array([0, 1, 0]) - u * u[:, 1:2]) * (dy / np.hypot(y, p.f))[:, None]
        c, A, cd, vel = self.pose(l, axis)
        n = at(A, u)
        return c, n, at(A, us), cd, at(A, np.cross(vel, u)), A

    def jac(self, X, uv, axis=None):
        c, n, ns, cd, nl, _ = self.bundle(uv, axis)
        rho = norm(X - c, axis=1)[:, None]
        assert np.max(norm(c + rho * n - X, axis=1)) < 1e-8
        return np.linalg.inv(np.stack([rho * ns, cd + rho * nl, n], axis=-1))[:, :2]

    def validate(self, X, uv, axis):
        J = self.jac(X, uv, axis)
        h = 0.005
        num = np.stack(
            [
                (self.project(X + h * a, axis) - self.project(X - h * a, axis)) / (2 * h)
                for a in np.eye(3)
            ],
            axis=-1,
        )
        dif = abs(J - num).max()
        assert dif < 5.0e-7
        return dif


def design(cams):
    c = cams[0]
    B = c.project(0.5 * np.eye(3)[:2]) - c.project(-0.5 * np.eye(3)[:2])
    t = np.arange(16) * np.pi / 8
    X = np.vstack([np.zeros(2), *[r * np.c_[np.cos(t), np.sin(t)] for r in (4, 8, 12, 16)]])
    z = 2 * ((X * X).sum(1) / 256.0 - 1)
    uv = c.zero + X @ B
    orig, n, *_ = c.bundle(uv)
    xyz = orig + ((z - orig[:, 2]) / n[:, 2])[:, None] * n
    xyz[:, 2] = z
    assert np.max(norm(xyz[:, :2], axis=1)) < 17
    ell = np.zeros(len(z))
    ell[0] = -1
    ell[-16:] = 1 / 16
    return xyz, np.array([uv] + [m.project(xyz) for m in cams[1:]]), ell


def bundle_solution(cams, uv, z, axes, ell):
    # Fit all 65 heights as one constrained linear system, without PG01's elimination.
    cc, nn = [], []
    for cam, u, a in zip(cams, uv, axes):
        c, n, *_ = cam.bundle(u, a)
        cc.append(c)
        nn.append(n / n[:, 2:3])
    q, C = np.array(nn), np.array(cc)
    base = C + (z[None, :, None] - C[:, :, 2:3]) * q
    A = ((q[1:, :, :2] - q[:1, :, :2])[..., None] * np.eye(len(z))[None, :, None, :]).reshape(
        -1, len(z)
    )
    b = (base[:1, :, :2] - base[1:, :, :2]).ravel()
    kkt = np.block([[A.T @ A, ell[:, None]], [ell[None, :], np.zeros((1, 1))]])
    h = np.linalg.solve(kkt, np.r_[A.T @ b, 0.020])[:-1]
    assert abs(ell @ h - 0.020) < 1e-13 and np.max(abs(h)) < 0.05
    return base[0] + q[0] * h[:, None], h


def scene(cams, ev, validate=False):
    xyz, u, ell = design(cams)
    a = np.array(ev["angular_vectors_urad"]) * 1.0e-6
    axes = [None] + [(np.r_[vec, 0.0], v[0, 1]) for vec, v in zip(a, u[1:])]
    moved, h = bundle_solution(cams, u, xyz[:, 2], axes, ell)
    up = np.array([c.project(moved, axis) for c, axis in zip(cams, axes)])
    J = np.array([c.jac(x, y) for c, x, y in zip(cams, [xyz] * len(cams), u)])
    K = np.array([c.jac(moved, v, ax) for c, v, ax in zip(cams, up, axes)])
    dif = up - u
    zero = max(abs(c.project(xyz) - v).max() for c, v in zip(cams, u))
    rec = dict(
        zero_px=zero,
        ring_mm=1000 * ell @ h,
        east_mm=1000 * (h[[-16, -8]].mean() - h[0]),
        south_mm=1000 * (h[[-12, -4]].mean() - h[0]),
        secondary_rms_px=rms(norm(dif[1:], axis=-1)),
        max_px=norm(dif, axis=-1).max(),
        min_line_separation_px=min(np.diff(np.sort(v[:, 1])).min() for v in u[1:]),
        secondary_rms_PG01_px=ev["forward"]["target"]["rms_px"],
        amplitude_urad=norm(a, axis=1) * 1e6,
    )
    if validate:
        rec["jac_max_diff_px_m"] = max(c.validate(moved, v, ax) for c, v, ax in zip(cams, up, axes))
    assert zero < 1.0e-8
    assert rec["secondary_rms_px"] < (1e-5 if len(cams) == 2 else 1e-3)
    return dict(cams=cams, X=xyz, Y=moved, u=u, up=up, J=J, K=K, axes=axes, rec=rec)


def run(fn, steps=(0.5, 0.25)):
    pb, cases = inputs()
    lon, lat = np.deg2rad([23.47307295726677, 0.67343984073622])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    E = np.column_stack((east, np.cross(east, up), up))
    with pb.camera_set(CACHE) as pool:
        out = {}
        for step in steps:
            cams = [Scan(pool[pid], 1735472.732069897 * up, E, step) for pid in PIDS]
            out[str(step)] = {}
            for k, indices in GROUPS.items():
                s = scene([cams[i] for i in indices], cases[k], step == steps[0])
                out[str(step)][k] = fn(s, k, step, cases[k])
    return out


def native(a):
    if isinstance(a, np.ndarray):
        return a.tolist()
    if isinstance(a, np.generic):
        return a.item()
    raise TypeError(type(a))


if __name__ == "__main__":
    print(json.dumps(run(lambda s, *args: s["rec"], (0.5,)), default=native, indent=1))
