"""Offline R164 layouts. One window, one width, two disjoint phases. No pixel or SPICE I/O."""
from functools import lru_cache
import json
import numpy as np

from .layout import HERE, grids, points, require
from .optimize import bits, union


@lru_cache(1)
def _read():
    def lines(name):
        return [json.loads(r) for r in (HERE/(name + ".jsonl")).read_text("ascii").splitlines()]
    g = {(r["k"], r["width"]): r for r in lines("graphs")}
    c = {tuple(r["tag"]): r["solution"] for r in lines("certificates")}
    t = {tuple(r["tag"]): r for r in lines("continuous")}
    return g, c, t, grids()[0]


def design(k, width, *, layout="original", layer="grid", policy="fair"):
    """Return certified locations and zero-based phase-local indices in fixed E033 order.

    layout: original / uniform / bands. layer: grid / real / guard / outer.
    policy: fair / count / maximum / d4-fair / d4-count. Maximum may delete a phase!
    """
    require(type(k) is int and type(width) is int, "integer window and width")
    require(layer in ("grid", "real", "guard", "outer"), "layer")
    require(policy in ("fair", "count", "maximum", "d4-fair", "d4-count"), "policy")
    require(layout in ("original", "uniform", "bands"), "layout")
    require(not (layout == "uniform" and layer == "grid"), "uniform uses continuous verification only")
    require(layout == "original" or not policy.startswith("d4-"), "not a square lattice")
    g, c, t, heights = _read()
    entry = g[k, width]
    tag = k, width, layout
    slope = sum(entry["slopes"])/2
    xy = points(*tag, slope)
    if layer in ("real", "guard"):
        r = t[(*tag, 0. if layer == "real" else .25)]
        tracks = r["tracks"]
        ref = r["solution"]
        sol = c[(*tag, ref)] if isinstance(ref, str) else ref
    else:
        tracks = [r[layer] for r in entry[layout]]
        sol = c[(*tag, layer)]
    if policy == "maximum":
        pick = sol["maximum"]
    elif policy.startswith("d4-"):
        pick = sol["d4"][policy[3:]]
    else:
        require(sol["sweep"]["complete"] and sol["sweep"]["quadrants"] is not None, "no complete solution")
        pick = sol["sweep"]["quadrants"][policy]
    a, b = (int(pick[key], 16) for key in ("a", "b"))
    for cam in tracks:
        require(not (union(int(cam["edges"][i], 16) for i in bits(a)) & b), "conflicting selection")
    i, j = (np.array(list(bits(mask)), dtype=int) for mask in (a, b))
    return dict(xy7=xy[i], xy6=xy[49 + j], ids7=i, ids6=j, h_m=heights[k].copy(),
                unweighted_upper=sol["maximum"]["total"], slope=slope if layout != "original" else 0.)


__all__ = ["design"]
