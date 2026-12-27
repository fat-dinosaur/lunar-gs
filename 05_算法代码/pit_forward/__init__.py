"""E029 synthetic pushbroom observations. No inverse problem or data fitting."""
from copy import copy
from dataclasses import dataclass
import numpy as np
from .model import Shape, Truth, truth, profile, reflectance, _material, _noise, require
from .geometry import N, View, _frames, _beam, _hit, _rotation, _angles

__all__ = ["simulate_a", "simulate_b", "profile", "reflectance", "truth",
           "Shape", "Truth", "Pair", "View"]


@dataclass(frozen=True, eq=False)
class Pair:
    epoch: str
    shape: Shape
    law: str
    sub: int
    noise: float
    views: tuple[View, View]

    @property
    def images(self):
        stack = np.stack([v.image for v in self.views])
        stack.flags.writeable = False
        return stack


def _simulate(epoch, group, world, law, rotate, noise, sub):
    scene = truth(group, world)
    require(type(sub) is int and sub in (2, 3), "sub must be 2 or 3")
    require(type(rotate) is bool, "rotate must be bool")
    require(law in ("lambert", "ls"), "unknown law")
    noise = float(noise)
    require(np.isfinite(noise) and noise >= 0., "noise must be finite and nonnegative")
    frames = _frames(epoch)
    a1 = _frames("A")[0] if world == "M" else None
    reference = (a1.sun, a1.view) if a1 is not None else None
    views = []
    for j, f in enumerate(frames):
        theta, phi = _angles(epoch, j, rotate)
        sun, view = _rotation(phi)@f.sun, _rotation(theta)@f.view
        p = _hit(_beam(epoch, j, sub), theta, scene)
        albedo = _material(group, world, p.x, p.y, law, reference)
        light = reflectance(p.zx, p.zy, sun, view, law)
        require(np.min(light) > 0., "back-facing or unlit point")
        image = (light*albedo).mean(axis=(-1, -2))
        if noise:
            image += noise*_noise(group, epoch, j, N)
        require(np.isfinite(image).all(), "nonfinite radiance")
        image.flags.writeable = sun.flags.writeable = view.flags.writeable = False
        # Keep changes to a caller's lens attributes out of the beam cache.
        views.append(View(f.camera.pid, f.sample0, f.line0, sun, view, theta, copy(f.camera), image))
    return Pair(epoch, scene.shape, law, sub, noise, tuple(views))


def simulate_a(group, world, *, law="lambert", rotate=False, noise=0.0, sub=2):
    """Only A. rotate changes the A2 solar azimuth by +85 degrees."""
    return _simulate("A", group, world, law, rotate, noise, sub)


def simulate_b(group, world, *, law="lambert", rotate=False, noise=0.0, sub=2):
    """Only B observations. rotate changes both B cameras by +42 degrees."""
    return _simulate("B", group, world, law, rotate, noise, sub)
