"""Rational outer bounds for already published, fixed-support contrasts."""
from fractions import Fraction as Q
from itertools import combinations, product

N = 13
GATE = Q(1, 100)
# Additional outward guards on *published* floating bounds, in metres.
PAD = Q(1, 10**9)
GRID_PAD = Q(1, 10**6)


def floor_um(x):
    return x * 10**6 // 1


def ceil_um(x):
    return -floor_um(-x)


def cuts(tracks):
    """Column j is the exact cut weight in orbit j. Fix slot 1 by complement."""
    return [[sum((v for (a, b), v in track["slots"].items() if p[a-1] != p[b-1]), Q())
             for track in tracks] for p in product((0, 1), repeat=5) if p[0] == 0]


def slopes(tracks):
    # For each retained set, L*extra_radius bounds worst loss of the average.
    columns = cuts(tracks)
    values = []
    for removed in (None, *range(N)):
        keep = [j for j in range(N) if j != removed]
        shared = max(sum(col[j] for j in keep) for col in columns)
        separate = sum(max(col[j] for col in columns) for j in keep)
        values.append((4*shared/len(keep), 4*separate/len(keep)))
    return values


def certify(full, deleted, lips=None):
    """full and deleted are lower bounds for the full and 13 retained means."""
    assert len(deleted) == N
    out = dict(full_lb_um=floor_um(full), loo_lb_um=floor_um(min(deleted)),
               full_positive=full > 0, full_gt_10mm=full > GATE,
               loo_positive=min(deleted) > 0, gate_certified=full > GATE and min(deleted) > 0)
    if lips and out["gate_certified"]:
        margins = [full - GATE, *deleted]
        for i, field in enumerate(("shared_extra_um", "by_orbit_extra_um")):
            # Largest integer micrometre radius strictly below *every* ratio.
            radius = min(m / slope[i] for m, slope in zip(margins, lips, strict=True))
            out[field] = ceil_um(radius) - 1
    return out


def independent_min(full, nominal, lips=None):
    """A separable adversary can use the nominal policy in the omitted orbit."""
    return certify(full, [(N*full - x)/(N-1) for x in nominal], lips)


def coupled_min(full, capacities, lips=None):
    """Shared policies cannot usually reset one orbit. Subtract a universal upper bound."""
    return certify(full, [(N*full - x)/(N-1) for x in capacities], lips)


def deletion_profile(lower, removed_upper):
    """Worst certified retained mean for deletion of k=0..12 complete tracks."""
    total = lower*N
    result = []
    for k, x in enumerate(sorted(removed_upper, reverse=True)):
        result.append(total/(N-k))
        total -= x
    return dict(minima_lb_um=list(map(floor_um, result)),
                through_positive=prefix([x > 0 for x in result]),
                through_10mm=prefix([x > GATE for x in result]))


def prefix(flags):
    return next((i-1 for i, ok in enumerate(flags) if not ok), len(flags)-1)


def frame_budget(tracks, nominal, lips):
    """Replace any k entire frames, permitting clustering. Bound by 2*capacity."""
    events = sorted(((2*size, j) for j, t in enumerate(tracks)
                     for size in t["frames"].values()), reverse=True)
    costs = [[x for x, j in events if j != removed] for removed in (None, *range(N))]
    left = [sum(nominal)] + [sum(nominal)-x for x in nominal]
    k = 0
    while True:
        cert = certify(left[0]/N, [x/(N-1) for x in left[1:]], lips)
        if not cert["gate_certified"] or k == len(events):
            break
        best = cert
        for i, policy in enumerate(costs):
            if k < len(policy):
                left[i] -= policy[k]
        k += 1
    return dict(any_frames=k-1, at_budget=best, next_full_lb_um=cert["full_lb_um"],
                one_per_orbit_damage_ub_um=ceil_um(
                    sum(2*max(d["frames"].values()) for d in tracks)/N))


def shrink_witness(bias, witness_upper, tracks):
    """Scale a published channel policy by a rational factor. No new score evaluation."""
    # For the path beta -> alpha beta, use actual slot differences instead of a box cut.
    radius = max(map(abs, bias))
    path = sum(v * 2*abs(bias[i-1]-bias[j-1]) for d in tracks
               for (i, j), v in d["slots"].items())/N
    assert radius == 1 and witness_upper < GATE and path > 0
    # Keep the displayed micrometre upper bound strictly below threshold too.
    scaled = max(0, floor_um((1-(GATE-Q(1, 10**6)-witness_upper)/path)*radius)+1)
    upper = witness_upper + (1-Q(scaled, 10**6)/radius)*path
    assert scaled <= 10**6 and upper < GATE
    return dict(radius_um=scaled, at_radius_ub_um=ceil_um(upper))


def orbit_swap_budget(capacities, gains, lips):
    """Allow arbitrary changes on a whole orbit's available edges, with support fixed."""
    harms = [a + b for a, b in zip(capacities, gains, strict=True)]
    k = max(range(N), key=harms.__getitem__)
    full = (sum(gains)-harms[k])/N
    loo = [(sum(gains)-gains[j]-max(h for i, h in enumerate(harms) if i != j))/(N-1)
           for j in range(N)]
    return dict(**certify(full, loo, lips), worst_index=k)


def orbit_breakdown(tracks, gains, orbits):
    """Symbolic tight bounds for unrestricted replacement. No replacement vectors.

    In the continuous ideal the comparison model is itself a consistent potential.
    Per-orbit common-phase rounding costs at most 1 mm times available mass
    for some phase, by averaging. No actual roundings are performed.
    """
    damage = [d["capacity"]+g for d, g in zip(tracks, gains, strict=True)]
    order = sorted(range(N), key=damage.__getitem__, reverse=True)

    def limits(subset):
        lo = (sum(gains)-sum(damage[i] for i in subset))/N
        up = lo + Q(1, 1000)*sum(tracks[i]["support"] for i in subset)/N
        return lo, up

    ix2 = list(combinations(range(N), 2))
    pairs = [limits(ix) for ix in ix2]
    robust = []
    for chosen, (lo, _) in zip(ix2, pairs, strict=True):
        largest = max(-tracks[i]["capacity"] if i in chosen else gains[i] for i in range(N))
        if lo > GATE and N*lo > largest:
            robust.append([orbits[i] for i in chosen])
    totals = {}
    for label, threshold in (("ten", GATE), ("zero", Q()), ("minus_ten", -GATE)):
        totals[label] = dict(always_above=sum(lo > threshold for lo, _ in pairs),
                             attainable_below_mm=sum(hi < threshold for _, hi in pairs),
                             undecided_mm=sum(lo <= threshold <= hi for lo, hi in pairs))
    worst = []
    for k in (1, 2, 3):
        chosen = order[:k]
        lo, up = limits(chosen)
        loo_hi = (N*up-max(gains[i] for i in range(N) if i not in chosen))/(N-1)
        # Upper bound on max leave-one for the *same* adversarial selection.
        # On any retained set each replaced track has its own rounding bound.
        high = [(-d["capacity"] + Q(1, 1000)*d["support"] if i in chosen else gains[i])
                for i, d in enumerate(tracks)]
        max_loo = (sum(high)-min(high))/(N-1)
        worst.append(dict(orbits=[orbits[j] for j in chosen], lower_um=floor_um(lo),
                          mm_attainable_ub_um=ceil_um(up), omit_best_clean_ub_um=ceil_um(loo_hi),
                          max_loo_ub_um=ceil_um(max_loo),
                          reverse_certified=up < -GATE and max_loo < 0))
    negative = [[orbits[i] for i in ix] for ix, (_, hi) in zip(ix2, pairs, strict=True) if hi < 0]
    return dict(pairs=totals, worst=worst, negative_pairs=negative, pair_gate_guaranteed=len(robust),
                robust_pairs=robust if len(robust) < len(pairs) else "all")
