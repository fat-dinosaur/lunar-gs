"""E020 all-window survey and deterministic feasibility. Does not draw sites."""
from next_sim import windows as prior
from .recipes import CFG, candidates, eligible, local, require

intervals = prior.intervals
support_intervals = local(prior.support_intervals, CFG=CFG)
audit = local(prior.audit, CFG=CFG, candidates=candidates, eligible=eligible,
              support_intervals=support_intervals)


def coverage(spans):
    pool = eligible(spans)
    dev = pool[CFG["development"]["site"]]["orbit"]
    edges = CFG["stations"]["latitude_edges_deg"]
    states, counts = {frozenset()}, []
    for a, b in zip(edges, edges[1:]):
        rows = [s for s in pool.values() if a <= s["lat"] < b and s["orbit"] != dev]
        tracks = {s["orbit"] for s in rows}
        counts.append((len(rows), len(tracks)))
        states = {q | {o} for q in states for o in tracks if o not in q}
    require(states, "five distinct orbits unavailable")
    return counts
