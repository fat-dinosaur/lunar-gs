"""Deterministic E014 station support, independent of scene seeds, texture and solvers."""
from functools import lru_cache
import math
from next_sim.physics import world
from next_sim.recipes import CFG, candidates, eligible, require, signature


def intervals(heights, feasible, tol=.1):
    # E008 site check: bracket changes and keep the known feasible side.
    valid = [feasible(z) for z in heights]
    out = []
    low = heights[0] if valid[0] else None
    for i, (left, right) in enumerate(zip(valid, valid[1:])):
        if left == right:
            continue
        a, b = heights[i:i+2]
        while b-a > tol:
            m = (a+b)/2.
            if feasible(m) == left:
                a = m
            else:
                b = m
        if left:
            out.append([low, a])
        else:
            low = b
    if valid[-1]:
        out.append([low, heights[-1]])
    return out


def support_intervals(cams, position):
    lon, lat = position["lon"], position["lat"]
    inset = CFG["stations"]["inset_px"]

    @lru_cache(maxsize=None)
    def feasible(z):
        point = world(lon, lat, z)
        for c in cams.values():
            s, l = c.project(point)
            require(math.isfinite(s) and math.isfinite(l), "nonfinite projection")
            if min(s-c.span[0]+.5, c.span[1]-.5-s, l+.5, c.nl-.5-l) <= inset:
                return False
            if point @ (c.pose(l)[0]-point) <= 0:
                return False
        return True

    return intervals(list(range(-11000, 11001, 250)), feasible)


def audit(cams):
    """Returns the complete interval map and counts. Never calls the held sampler."""
    require(tuple(cams) == tuple(CFG["camera"]), "wrong camera order")
    pop = candidates()
    spans = {key:support_intervals(cams, row) for key, row in pop.items()}
    pool = eligible(spans)
    edges = CFG["stations"]["latitude_edges_deg"]
    dev = CFG["development"]["site"]
    dev_orbit = pop[dev]["orbit"]
    counts = []
    possible = {frozenset()}
    for a, b in zip(edges, edges[1:]):
        rows = [v for v in pool.values() if a <= v["lat"] < b and v["orbit"] != dev_orbit]
        orbits = {v["orbit"] for v in rows}
        counts.append(dict(stations=len(rows), orbits=len(orbits)))
        possible = {prefix | {o} for prefix in possible for o in orbits if o not in prefix}
    require(possible, "not enough distinct orbits over all five bands")
    return spans, dict(population=len(pop), approved=len(pool), bands_excluding_dev_orbit=counts,
                       intervals_sha256=signature(spans), development_support_m=spans[dev])
