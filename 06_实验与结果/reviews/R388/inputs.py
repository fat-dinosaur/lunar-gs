"""Artificial fixtures. These and the scoring module are outside the estimator."""
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
first = runpy.run_path(str(HERE/"first.py"))
ray = first["ray"]
NAMES = ("W1", "N", "weak", "off", "yaw", "cover", "surface", "same", "integral", "tiny")


def fixture(name):
    if name not in NAMES:
        raise KeyError(name)
    cam = ray.Camera(2073.6 if name == "N" else 300., .30)
    xyz = np.array([0., 0., 2.])
    size = np.array([.06, .035, .09])
    if name == "N":
        size *= .1
    if name == "off":
        xyz[:2] = [.35, .25]
    if name == "tiny":
        size /= 15.
        xyz[:2] = np.array([.38, -.29])*2/cam.f
    rot = Rotation.from_euler("ZYX", [25., 35., -15.], degrees=True).as_matrix()
    return cam, xyz, rot @ np.diag(size**2) @ rot.T


def grid(cam, xyz, side=65):
    u, v, d = cam.f/xyz[2]*np.r_[xyz[:2], cam.baseline]
    y, x = np.indices((side, side))
    p = np.c_[x.ravel(), y.ravel()].astype(float)-side//2
    coords = np.vstack([p+np.rint([u-i*d, v]) for i in [0, 1]])
    return coords, np.repeat([0., 1.], len(p))


def images(name):
    cam, xyz, cov = fixture(name)
    pixels, eye = grid(cam, xyz)
    right = eye == 1
    turn = Rotation.from_euler("Y", .1, degrees=True).as_matrix()
    layers = np.zeros_like(eye)
    for dx in [-.375, -.125, .125, .375]:
        for dy in [-.375, -.125, .125, .375]:
            sub = pixels+[dx, dy]
            if name == "yaw":
                dirs = np.c_[sub[right]/cam.f, np.ones(right.sum())] @ turn.T
                sub[right] = cam.f*dirs[:, :2]/dirs[:, 2, None]
            unit = ray.ray_value(cam, xyz, cov, sub, eye)
            if name == "surface":
                unit = np.exp(-.5*(-2*np.log(np.maximum(unit, 1e-300)))**1.3)
            if name == "integral":
                peak = np.tile(xyz, (len(eye), 1))
                peak[:, 0] -= eye*cam.baseline
                line = np.c_[sub/cam.f, np.ones(len(eye))]
                def power(dirs):
                    return ((dirs @ np.linalg.inv(cov))*dirs).sum(1)/(dirs*dirs).sum(1)
                unit *= np.sqrt(power(peak)/power(line))
            out = .15+(.1 if name == "weak" else .70)*unit
            if name in ("cover", "same"):
                center = xyz+[1.5*np.sqrt(cov[0, 0]), 0., 0.]
                alpha = .7*ray.ray_value(cam, center, cov, sub, eye)
                out = (1-alpha)*out+alpha*(.22 if name == "cover" else .85)
            layers += out/16.
    return cam, ray.Observations(pixels, eye, layers, .005)


def noisy(obs, seed):
    gen = np.random.default_rng(seed)
    return ray.Observations(obs.pixel, obs.eye, obs.y+gen.normal(0., obs.noise, obs.y.shape),
                            obs.noise)
