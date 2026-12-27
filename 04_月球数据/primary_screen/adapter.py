"""Geometry-only planning and fixed registration-panel comparison. No data transport."""
from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from primary_reader import INTERIOR, PIDS, Window, check_camera

from .screen import Scan, limits, require, screen


def plan_windows(k, cameras):
    """Conservative native rectangles for the full pressure box. Not a read request.

    Uses the A-only primary_gate monotonicity result, NOT a general camera contract.
    """
    low, high = limits(k)
    require(set(cameras) == set(PIDS), "need the registered A cameras")
    e, n, h = np.meshgrid([-164., 164.], 256*k+np.array([-164., 164.]), [low, high])
    boxes = {}
    for pid in PIDS:
        cam = cameras[pid]
        require(check_camera(cam, pid).startswith("batch"), "batch A only")
        p = cam.project(e, n, h, min_margin=64.)
        require(p.valid.all() and np.isfinite(p.sample+p.line).all(), "corner not supported")
        # Three native pixels each side: nearest integer +/-1 plus numerical guard.
        w = Window(floor(p.line.min())-3, ceil(p.line.max())+4,
                   floor(p.sample.min())-3, ceil(p.sample.max())+4)
        require(w.sample0 >= INTERIOR[0] and w.sample1 <= INTERIOR[1], "outside reader interior")
        boxes[pid] = w
    return boxes


@dataclass(frozen=True)
class Panel:
    scans: tuple[Scan, ...]
    status: str
    reasons: tuple[str, ...]


def panel(k, cameras, blocks, scenarios):
    """Retain all fixed scenarios. A failed or incompatible alternative vetoes consensus."""
    configs = tuple(scenarios)
    require(len(configs) >= 2, "panel needs at least two fixed registrations")
    profiles = tuple(screen(k, cameras, blocks, shifts=shifts) for shifts in configs)
    require(len({s.shifts for s in profiles}) == len(profiles), "duplicate registration")
    require(((0., 0.), (0., 0.)) in {s.shifts for s in profiles}, "include nominal")
    reasons = []
    if any(s.reasons for s in profiles):
        reasons.append("failed_scenario")
    spans = [bounds for s in profiles for bounds in s.spans]
    if spans:
        if min(b for a, b in spans) < max(a for a, b in spans):
            reasons.append("no_shared_interval")
        if max(b for a, b in spans)-min(a for a, b in spans) > 4.:
            reasons.append("registration_spread")
    return Panel(profiles, "reject" if reasons else "conditional_panel", tuple(reasons))
