"""Manufactured two-camera world. No SPICE calls, external inputs or data paths."""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .bindings import FRAME, PIDS, R, Strip
from .solver import Identity, Solver


SYNTHETIC = Identity((.001, .001), (("-85", "analytic-origin"),
                     ("-85000", "analytic-scan"), ("-85610", "analytic-head")), 3)


class Runtime:
    PIDS, R, FRAME = PIDS, R, FRAME

    @staticmethod
    def world(lon, lat, h=0.):
        a, b = np.deg2rad([lon, lat])
        return (R+h)*np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])

    @staticmethod
    def esu(p):
        up = p/np.linalg.norm(p)
        east = np.array([-p[1], p[0], 0.])
        east /= np.linalg.norm(east)
        return np.column_stack((east, np.cross(east, up), up))

    @staticmethod
    def build(geometry, cams, lon, lat, half=245):
        g = geometry.Grid(lon, lat)
        return tuple(geometry.Lines(g, cams[pid], half=half) for pid in PIDS)


class Camera:
    nl, ns, span, id = 52224, 5064, (24, 5024), -85610
    f, bore, k, pitch, period = 701.57, 2496., 1.83e-5, -.007, .001

    def __init__(self, index):
        self.pid = PIDS[index]
        self.base = 10000+6000*index
        self.speed = 1.25
        tilt = (-.23, .23)[index]
        self.center = np.array([R+125000., -tilt*125000., 0.])
        self.track = np.array([0., 0., -1.])
        axis = np.array([-1., tilt, 0.])/np.hypot(1., tilt)
        self.rot = np.column_stack((self.track, np.cross(axis, self.track), axis))

    def pose(self, line):
        return self.center+(line-self.base)*self.speed*self.track, self.rot

    def project(self, xyz):
        d = (np.asarray(xyz)-self.center)@self.rot
        yu = self.f*d[1]/d[2]
        u = 2*yu/(1+np.sqrt(1-4*self.k*yu**2))/self.pitch+self.bore-1
        return u, self.base+d[0]/self.speed

    def inside(self, sample, line):
        return 23.5 <= sample < 5023.5 and -.5 <= line < self.nl-.5

    def direction(self, samples):
        y = (np.asarray(samples)-self.bore+1)*self.pitch
        d = self.rot[:, 2]+(y/(1+self.k*y*y)/self.f)[..., None]*self.rot[:, 1]
        return d/np.linalg.norm(d, axis=-1, keepdims=True)

    def ray(self, sample, line):
        return SimpleNamespace(center=self.pose(line)[0], direction=self.direction(sample))


class Cameras(dict):
    def __init__(self):
        super().__init__((pid, Camera(i)) for i, pid in enumerate(PIDS))
        self.coverage = {p: {k: dict(file=f, margin_s=1.) for k, f in SYNTHETIC.files}
                         for p in PIDS}
        self.model = SimpleNamespace(sp=SimpleNamespace(ktotal=lambda kind: 3))


def setup():
    return Solver(Runtime, SYNTHETIC), Cameras()


def strips(cams, *, height=48., bias=6., empty=False):
    # Constant radial sphere, analytical ray intersections, one shared new texture.
    if not empty:
        rng = np.random.default_rng(140503)
        noise = rng.standard_normal((560, 5600), dtype=np.float32)
        tex = .5+.22*gaussian_filter(noise, 1.4)+.60*gaussian_filter(noise, 4.)
    output = []
    for i, pid in enumerate(PIDS):
        cam = cams[pid]
        top = cam.base-200
        frame = np.full((400, 5064), np.nan, np.float32)
        if not empty:
            directions = cam.direction(np.arange(5064))
            for start in range(0, 400, 20):
                lines = np.arange(start, start+20)+top-i*bias
                centers = cam.center+((lines-cam.base)*cam.speed)[:, None]*cam.track
                dot = centers@directions.T
                ct = (centers*centers).sum(axis=1)[:, None]-(R+height)**2
                t = -dot-np.sqrt(dot**2-ct)
                x, y, z = (centers[:, None, k]+directions[:, k]*t for k in range(3))
                east, south = R*np.arctan2(y, x), -R*np.arcsin(z/(R+height))
                frame[start:start+20] = map_coordinates(tex, [280+south/1.5, 2800+east/1.5],
                                                       order=1, mode="constant", cval=np.nan)
        output.append(Strip(frame, top))
    return tuple(output)
