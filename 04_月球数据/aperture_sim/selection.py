"""E022. Keep the E020 draw and its RNG call order. Only the eligible set changes."""
from collections import Counter
from copy import deepcopy
from itertools import permutations
from math import prod

from eimmart_sim import recipes as r, release20 as base

GROUPS = ("a", "b")
ORBITS = (1863, 3081, 4124, 4992, 7773, 8296)
DEV = r.CFG["development"]["site"]
BANDS = r.CFG["stations"]["latitude_edges_deg"]
N = base.COUNT
need = base.need


def population():
    """No seed or sampling. Check the entire public support table before restriction."""
    spans = base.station_table(base.read(base.WINDOWS), base.camera.WINDOWS_SHA)
    pool = r.eligible(spans)
    need(len(spans) == 364 and len(pool) == 308 and pool[DEV]["orbit"] == 9686,
         "E020 station census")
    out = {k: q for k, q in pool.items() if q["orbit"] in ORBITS}
    need(len(out) == 118 and {q["orbit"] for q in out.values()} == set(ORBITS), "E022 census")
    return out | {DEV: pool[DEV]}  # Sentinel for the original population() only.


def feasibility(pool):
    """Count assignments without a draw. Every possible group A must leave a valid B."""
    cells = [Counter(q["orbit"] for q in pool.values()
                     if lo <= q["lat"] < hi and q["orbit"] in ORBITS)
             for lo, hi in zip(BANDS, BANDS[1:])]
    orders = [p for p in permutations(ORBITS, N) if all(c[o] for c, o in zip(cells, p))]
    need(orders, "no group A assignment")

    def ways(p, first=()):
        return prod(c[o]-int(bool(first) and first[j] == o) for j, (c, o) in enumerate(zip(cells, p)))

    remaining = [sum(ways(p, a) for p in orders) for a in orders]
    need(min(remaining) > 0, "a possible A blocks B")
    return dict(allowed_orbits=list(ORBITS), windows_per_band=[sum(c.values()) for c in cells],
                by_band_orbit=[[c[o] for o in ORBITS] for c in cells],
                orbit_assignments=len(orders), a_window_sets=sum(ways(a) for a in orders),
                minimum_b_window_sets=min(remaining), maximum_b_window_sets=max(remaining))


def seeds_ok(seeds, commitments):
    need(set(seeds) == set(commitments) == set(GROUPS)
         and all(type(seeds[g]) is bytes and len(seeds[g]) == 32
                 and base.digest(seeds[g]) == commitments[g] for g in GROUPS)
         and commitments["a"] != commitments["b"], "two distinct committed 32-byte seeds required")


def _select(seeds, commitments, pool):
    """Owner calls only after freezing both commitments. Tests use fabricated stations."""
    seeds_ok(seeds, commitments)
    need(pool[DEV]["orbit"] == 9686 and all(k == DEV or v["orbit"] in ORBITS
         for k, v in pool.items()), "unexpected source orbit")
    cases, used = {}, set()
    for group in GROUPS:
        remaining = {k: q for k, q in pool.items() if k not in used}
        cfg = deepcopy(r.CFG)
        cfg["seed_sha256"] = commitments[group]

        def permit():
            seeds_ok(seeds, commitments)
            need(cfg["held_count"] == N == 5, "expected five prescriptions")

        # This dictionary has already passed eligible(). The legacy RNG sees only the
        # sorted keys of each band; dev excludes itself before the first shuffle.
        draw = r.local(r.prior.draw, require_release=permit, CFG=cfg, eligible=lambda sites: sites,
                       population=r.local(r.prior.population, CFG=cfg))
        batch = draw(seeds[group], cfg["development"], remaining)
        base.validate_selection(batch, remaining, DEV, BANDS)
        keys = {c["site"] for c in batch}
        need(len(keys) == N and used.isdisjoint(keys) and DEV not in keys, "window reuse")
        used.update(keys)
        cases[group] = batch
    return cases
