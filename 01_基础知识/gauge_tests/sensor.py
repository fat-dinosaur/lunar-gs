"""Independent GT01 point generator, ray inverse, and full planar crossing solver."""
import csv
from pathlib import Path
import sys

import numpy as np
from numpy.linalg import norm
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PG = HERE.parent/"pushbroom_gauge"
sys.path.insert(0, str(PG))
from rays import PIDS, pb, centres, sources  # noqa: E402


def pair_ids():
    with (ROOT/"04_月球数据/orbit/scenes.csv").open(encoding="utf8", newline="") as file:
        listed = [row["PRODUCT_ID"] for row in csv.DictReader(file) if row["FRAME_ID"] == "RIGHT"]
    assert tuple(listed) == PIDS
    return {"2011": listed[:2], "2013": listed[2:]}


def distortion(cam, x):
    y = cam.pitch*(x+1.-cam.bore)
    undist = y/(1+cam.k*y*y)
    rays = np.stack((np.zeros_like(x), undist, np.full_like(x, cam.f)), axis=1)
    return rays/norm(rays, axis=1)[:, None]


class Sensor:
    def __init__(self, cam, centre, axes, step=.04):
        self.cam = cam
        self.step, self.axes, self.centre = step, axes, centre
        self.origin = self.project(np.zeros((1, 3)))[0]
        samples = np.vstack((np.eye(3)[:2], -np.eye(3)[:2]))
        pts = self.project(.5*samples)
        self.B = (pts[:2]-pts[2:]).T
        self.pitch = abs(cam.pitch)/cam.f

    def pose(self, line):
        a, b = line-self.step, line+self.step
        ca, ra = self.cam.pose(a)
        cb, rb = self.cam.pose(b)
        left = (self.cam.et(a)-self.cam.et0)/self.cam.period
        right = (self.cam.et(b)-self.cam.et0)/self.cam.period
        t = (line-left)/(right-left)
        assert 0 <= t <= 1
        C = self.axes.T@(ca-self.centre+t*(cb-ca))
        R = self.axes.T@((1-t)*ra+t*rb)
        return C, R

    def make(self, pixels):
        if not all(self.cam.inside(*uv) for uv in pixels):
            raise ValueError("outside camera")
        # Evaluate each exact acquisition line once even for a three-point set.
        unique, inverse = np.unique(pixels[:, 1], return_inverse=True)
        centres_, rotations = zip(*(self.pose(line) for line in unique), strict=True)
        u, _, v = np.linalg.svd(rotations)
        return Rays(self, pixels, np.array(centres_)[inverse], (u@v)[inverse])

    def project(self, local, law=None, initial=None):
        """Secant inversion around the perturbed scan-plane zero, with ET refinement."""
        if max(norm(local[:, :2], axis=1)) > 60 or max(abs(local[:, 2])) > 12:
            raise ValueError("outside synthetic domain")
        out = []
        for i, xyz in enumerate(local):
            def residual(line):
                c, rot = self.pose(line)
                v = rot.T@(xyz-c)
                if law is not None:
                    v = Rotation.from_rotvec(law(line)).inv().apply(v)
                return v

            if initial is None:
                l0 = self.cam.project(self.centre+self.axes@xyz)[1]
            else:
                l0 = initial[i, 1]
            lo, hi = l0-.1, l0+.1
            left, right = residual(lo)[0], residual(hi)[0]
            for _ in range(6):
                ln = hi-right*(hi-lo)/(right-left)
                raw = residual(ln)
                if abs(raw[0]) < 1e-9:
                    break
                lo, left, hi, right = hi, right, ln, raw[0]
            assert abs(raw[0]) < 1e-7 and raw[2] > 0
            y = self.cam.f*raw[1]/raw[2]
            d = 2*y/(1+np.sqrt(1-4*self.cam.k*y*y))
            smp = d/self.cam.pitch + self.cam.bore-1
            assert self.cam.inside(smp, ln)
            out.append([smp, ln])
        return np.array(out)


class Rays:
    def __init__(self, sensor, pixel, positions, rotations):
        self.sensor, self.uv, self.c, self.r = sensor, pixel, positions, rotations
        self.u = distortion(sensor.cam, pixel[:, 0])
        self.utc = (pixel[:, 1]-pixel[0, 1])*sensor.cam.period
        self.dir = (rotations@self.u[:, :, None])[:, :, 0]
        self.v = self.slope()

    def slope(self, theta=None):
        if theta is None:
            d = self.dir
        else:
            local = Rotation.from_rotvec(theta).apply(self.u)
            d = (self.r@local[:, :, None])[:, :, 0]
        assert max(d[:, 2]) < -.5
        return d[:, :2]/d[:, 2:]

    def at(self, z, angles=None):
        xy = self.c[:, :2] + (z-self.c[:, 2])[:, None]*self.slope(angles)
        return np.c_[xy, z]


def intersect(ref, sec, theta=None, ref_theta=None):
    v1, v2 = ref.slope(ref_theta), sec.slope(theta)
    d = v1-v2
    w = (ref.c[:, :2] - sec.c[:, :2] -
         ref.c[:, 2:]*v1 + sec.c[:, 2:]*v2)
    den = (d*d).sum(1)
    assert min(den) > .01
    z = -np.sum(d*w, axis=1)/den
    return z, w+z[:, None]*d, d


def harmonic(sec, coefficient, frequency=6., phase=0.):
    centre_line = sec.uv[0, 1]

    def law(line):
        seconds = (line-centre_line)*sec.sensor.cam.period
        wave = np.cos(2*np.pi*frequency*seconds+phase)-np.cos(phase)
        return np.asarray(wave)[..., None]*np.asarray(coefficient)*1e-6

    return law


def layout(sensor, row_shift=0.):
    angle = np.arange(16)*np.pi/8
    xy = np.vstack(([0., 0.], 16*np.c_[np.cos(angle), np.sin(angle)]))
    primary = sensor.origin+xy@sensor.B.T
    P = 36/norm(np.linalg.inv(sensor.B)[:, 0])
    return sensor.make(np.vstack([primary, primary+[-P, row_shift], primary+[P, row_shift]]))


def terrain(asym=.03, guards=(0., 0.), isolated=0.):
    angle = np.arange(16)*np.pi/8
    centre = np.r_[-2., asym*np.cos(2*angle)]
    if isolated:
        centre[1] += isolated
    left = np.r_[-guards[0], np.zeros(16)]
    right = np.r_[-guards[1], np.zeros(16)]
    return np.r_[centre, left, right]


ELL = np.r_[-1., np.ones(16)/16]
LEFT_RIGHT = np.array([1., -.5, -.5])
CONTRAST = np.outer(LEFT_RIGHT, ELL).ravel()


def measures(z):
    main = z[:17]
    ring = main[1:]
    return np.array([ELL@main, .5*(main[1]+main[9])-main[0], .5*(main[5]+main[13])-main[0],
                     np.median(ring)-main[0], CONTRAST@z])


def capture(refsensor, sec, z, law, ref_axis=None):
    world = sec.at(z, law(sec.uv[:, 1]))
    ref = refsensor.make(refsensor.project(world))
    if ref_axis is not None:
        offset = harmonic(ref, ref_axis, phase=.4)
        ref = refsensor.make(refsensor.project(world, offset, ref.uv))
    return ref
