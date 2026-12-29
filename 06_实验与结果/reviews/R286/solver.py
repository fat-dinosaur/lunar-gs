"""R286. No generator, scene labels, ground truth or persistent estimator state."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

_spec = importlib.util.spec_from_file_location(
    "r273_algorithm", Path(__file__).resolve().parents[1] / "R273" / "upstream.py")
old = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = old
_spec.loader.exec_module(old)
Camera, D = old.Camera, old.D
ARMS = ("none", "box2", "gauss2", "witness", "panel", "unseen", "free")


@dataclass
class Solution:
    disparity: np.ndarray
    cloud: old.Cloud
    support_eye: np.ndarray  # +1 left, -1 right, 0 unchanged or legacy


def field(modes, view_cost, camera, ref, s, kernel):
    """Strongest single occluder on another central ray in view s."""
    if kernel == "gauss":
        state = old.lift(modes, ref, camera)
    elif kernel in ("analytic", "panel"):
        state = modes
    else:
        raise ValueError(kernel)
    d, shift, width, gain, cond = old.features(state, camera, s)
    # Matching loss on the proposed foreground, not the query.
    registered = np.take_along_axis(view_cost, np.searchsorted(D, modes.disparity), axis=2)
    weight = modes.mass * np.exp(-registered / .060)
    out = np.zeros_like(view_cost)
    for k in range(1, 14):
        src, dst = slice(None, -k), slice(k, None)
        if s < 0:
            src, dst = dst, src
        dx = k + D - shift[:, src, :, None]
        dz = d[:, src, :, None] - D - .75
        if kernel == "panel":
            hit = np.maximum(1. - np.abs(dx), 0.) * (dz > 0)
        else:
            along = (dz + gain[:, src, :, None] * dx) / cond[:, src, :, None]
            hit = np.exp(-.5 * np.square(dx / width[:, src, :, None])) * ndtr(along)
        cover = np.sum(weight[:, src, :, None] * hit, axis=2)
        np.maximum(out[:, dst], cover, out=out[:, dst])
    return out


def decide(seed, side, cover, arm):
    """Competing explanations. No updated estimate feeds into any other pixel."""
    h = seed.argmin(axis=2)
    y, x = np.indices(h.shape)
    if arm == "unseen":
        support = np.ones_like(side)
    else:
        # If this eye sees the proposal, its opposite eye must have the blocker.
        support = cover[::-1] * (1. - cover)
    extra = .003 - .004 * np.log(np.maximum(support, 1.e-30))
    proposal = np.where(support > 0., side + extra, np.inf)
    # First compare proposals with the joint explanation, then refuse near jumps.
    which = proposal.min(axis=-1).argmin(axis=0)
    label = proposal.argmin(axis=-1)[which, y, x]
    take = (proposal[which, y, x, label] < seed[y, x, h]) & (label != h)
    if arm != "free":
        take &= label < h
    eye = np.where(take, 1 - 2 * which, 0).astype(np.int8)
    return np.where(take, label, h), eye


def solve(images, camera, arm="witness", *, analytic=False):
    """A frozen, single-example API. Images in center, left, right order."""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ("none", "box2", "gauss2"):
        item = old.reconstruct(images, camera, arm)
        return Solution(item["disparity"], item["cloud"], np.zeros(images.shape[1:], np.int8))
    if images.shape != (3, 56, 104) or not np.all((images >= 0.) & (images <= 1.)):
        raise ValueError("invalid image stack")
    if camera.f <= 0 or camera.b <= 0:
        raise ValueError("invalid calibration")
    costs = old.image_costs(images)
    ref = images[0]
    seed = old.paths(costs.mean(0), ref)
    side = np.stack([old.paths(c, ref) for c in costs])
    kernel = "panel" if arm == "panel" else ("analytic" if analytic else "gauss")
    cover = None
    if arm != "unseen":
        cover = np.stack([field(old.modes_from(l, 2), c, camera, ref, s, kernel)
                          for l, c, s in zip(side, costs, old.SIDES, strict=True)])
    label, eye = decide(seed, side, cover, arm)
    # Same three precomputed path volumes. Emit one selected depth per central ray.
    selected = np.where((eye == 1)[..., None], side[0],
                        np.where((eye == -1)[..., None], side[1], seed))
    at = label[..., None]
    w = np.zeros_like(at, dtype=float)
    for j in (at - 1, at + 1):
        cost = np.take_along_axis(selected, j.clip(0, len(D) - 1), -1)
        logw = (np.take_along_axis(selected, at, -1) - cost) / .010
        w += np.where((j >= 0) & (j < len(D)), np.exp(logw), 0.)
    sd = np.sqrt(.25 / 12 + .25 * w / (1 + w))
    output = old.Modes(D[at], sd, np.ones_like(sd))
    return Solution(D[label], old.lift(output, ref, camera), eye)
