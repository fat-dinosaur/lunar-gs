"""Finite radial support checks for an already-open in-memory camera pair."""
from functools import lru_cache
import math

import numpy as np

if __package__:
    from .runtime import R, check, esu, project, world
else:
    from runtime import R, check, esu, project, world


def visible(cams, views, guard_px):
    check(guard_px >= 0 and math.isfinite(guard_px), "invalid guard")
    check(len(cams) == 2 and set(cams) == set(views), "unexpected cameras")
    for pid, cam in cams.items():
        v = views[pid]
        if not v["inside"]:
            return False
        u, l = v["sample"], v["line"]
        # Keep the half-open science interval even at the raised guard.
        if not (cam.inside(u-guard_px, l-guard_px) and cam.inside(u+guard_px, l+guard_px)):
            return False
    return True


def windows(nodes, allowed, tolerance=.1):
    """Keep the feasible side of bracketed transitions. Unseen gaps remain possible."""
    check(0 < tolerance < math.inf and len(nodes) >= 2 and all(math.isfinite(v) for v in nodes)
          and all(a < b for a, b in zip(nodes, nodes[1:])), "invalid sweep")
    states = [allowed(h) for h in nodes]
    result = []
    start = nodes[0] if states[0] else None
    for j in range(1, len(nodes)):
        before, after = states[j-1], states[j]
        if before == after:
            continue
        a, b = nodes[j-1], nodes[j]
        while b-a > tolerance:
            m = (a+b)/2
            check(a < m < b, "insufficient precision")
            if allowed(m) == before:
                a = m
            else:
                b = m
        if before:
            result.append([start, a])
            start = None
        else:
            start = b
    if start is not None:
        result.append([start, nodes[-1]])
    return result


def corners(lon, lat, half_m):
    """Four sphere-exponential offsets ±half_m east and ±half_m south."""
    check(0 < half_m < R, "invalid patch")
    p = world(lon, lat)
    e, s = esu(p).T[:2]
    angle = math.sqrt(2)*half_m/R
    for i in (-1, 1):
        for j in (-1, 1):
            v = math.cos(angle)*p/R+math.sin(angle)*(i*e+j*s)/math.sqrt(2)
            yield math.degrees(math.atan2(v[1], v[0])) % 360, math.degrees(math.asin(v[2]))


def sweep(cams, lon, lat, half_m=87.):
    """Always retain both successful and failed height nodes."""
    points = [(lon, lat), *corners(lon, lat, half_m)]
    h = list(range(-11000, 11001, 250))

    @lru_cache(maxsize=None)
    def at(k, z):
        return project(cams, *points[k], z)

    def good(z, margin, n):
        return all(visible(cams, at(i, z), margin) for i in range(n))

    results = {}
    for guard in (0, 64):
        for name, n in (("center", 1), ("five", 5)):
            def allowed(z):
                return good(z, guard, n)
            flags = [allowed(z) for z in h]
            fine, coarse = [windows(nodes, allowed) for nodes in (h, h[::2])]
            stable = len(fine) == len(coarse) and all(
                abs(u-v) <= .1 for a, b in zip(fine, coarse) for u, v in zip(a, b))
            results[f"{name}_{guard}px"] = dict(count=sum(flags), total=len(h), zero=allowed(0),
                                                 mask="".join("1" if flag else "0" for flag in flags),
                                                 sampled_windows_m=fine, stable_vs_500m=stable)
    return dict(heights_m=[h[0], h[-1], 250], half_m=half_m, zero=at(0, 0), checks=results)
