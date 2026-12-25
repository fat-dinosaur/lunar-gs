"""Only analytic terrains evaluated at the three frozen position arrays."""
import numpy as np
from numpy.linalg import norm

from geometry import DAYS
from score import aggregate, design, extremizer, profile, support

KAPPA = .02
GRID = np.linspace(-.10, .10, 21)
DENSE = np.linspace(-.10, .10, 2001)


def terrain(x, s, amplitude=1.):
    return (100.+2*s-3*x+6*amplitude*np.sin(2*np.pi*s/12+.8*x)
            +1.5*np.cos(2*np.pi*s/25-.4*x))


def generate(p, kind, grid):
    x, s = p.east, p.north
    y = terrain(x, s)
    u = x[None, :]+grid[:, None]
    if kind == "amplitude":
        return terrain(u, s, .95), terrain(u, s, .65), y
    if kind == "shift":
        return terrain(u, s), terrain(u+.08, s), y
    if kind == "strips":
        # The three disjoint tracks have independent registration errors in B.
        sign = 1 if p.date != DAYS[1] else -1
        return terrain(u, s), terrain(u+sign*.08, s), y
    if kind == "drift":
        return terrain(u, s), terrain(u, s)+np.sin(2*np.pi*s/60), y
    raise ValueError(kind)


def scenario(passes, kind, kappa=KAPPA, H=6.):
    # Horizontal |P_EE| <= 6*0.8²+1.5*0.4² = 4.08 on every tested strip.
    cap = (4.08, 4.08)
    coarse = [profile(p, GRID, *generate(p, kind, GRID), kappa, cap, H=H) for p in passes]
    result = aggregate(coarse)
    dense = [profile(p, DENSE, *generate(p, kind, DENSE), kappa, cap, H=H) for p in passes]
    fine = aggregate(dense)
    for key in ("common_m2", "independent_m2"):
        l, u = fine[key][1:3]
        lo, il, iu, hi = result[key]
        assert lo-1e-10 <= l <= il+1e-10 and iu-1e-10 <= u <= hi+1e-10
        result["dense_"+key] = [l, u]
    return result


def adversarial(passes):
    """Construct worst-case drift, then re-score corrected observations directly."""
    records = {}
    for i, p in enumerate(passes):
        s = p.north
        A, B, y = generate(p, "amplitude", GRID)
        info = profile(p, GRID, A, B, y, KAPPA, (4.08, 4.08))
        C, idx = design(p)
        h = 2*C.T@(C@(B-A).T)/len(C)
        target = support(s, h)
        gaps, equality = [], []
        for k in range(len(GRID)):
            drift = KAPPA*extremizer(s, h[:, k])
            gaps.append(abs(drift@h[:, k]-KAPPA*target[k]))
            for sign in (-1., 1.):
                z = y-sign*drift
                gap = np.mean((C@(B[k]-z))**2-(C@(A[k]-z))**2)
                equality.append(abs(gap-(info.obs[k]+sign*KAPPA*target[k])))
        affine = (80+27*i)+(i-1.5)*s
        other = profile(p, GRID, A, B, y+affine, KAPPA, (4.08, 4.08))
        leakage = max(abs(info.obs-other.obs))
        assert max(max(gaps), max(equality), leakage) < 1e-9
        # An equal-weight chord would leak even a pure slope on uneven sampling.
        naive = .5*(affine[idx[:, 0]]+affine[idx[:, 2]])-affine[idx[:, 1]]
        records[p.date] = dict(attainment_error_m2=max(equality), support_error_m2=max(gaps),
                               slope_leakage_m2=leakage, naive_leak_peak_m=max(abs(naive)),
                               drift_radius_over_triangle=info.stats["radius_m2"]/info.stats["triangle_radius_m2"],
                               utc_slope_sensitivity_m2_per_m_s=max(abs(p.time@h)))
    return records


def weighting(passes):
    counts = np.array([len(design(p)[0]) for p in passes])
    r = .5*(2.+sum(counts[:2])/counts[2])
    assert r > 2.
    gaps = []
    for p, target in zip(passes, (1., 1., -r), strict=True):
        C, _ = design(p)
        v = np.sin(2*np.pi*p.north/12)
        err = np.sqrt(abs(target)/np.mean((C@v)**2))*v
        A, B = np.zeros_like(v), err
        if target < 0.:
            A, B = B, A
        gaps.append(np.mean((C@B)**2-(C@A)**2))
    equal, pooled = np.mean(gaps), np.average(gaps, weights=counts)
    assert equal < 0. < pooled
    return dict(per_pass_m2=gaps, equal_m2=equal, pooled_m2=pooled)


def rejection(passes):
    rows = []
    checks = set()

    def need_reject(name, f):
        try:
            f()
        except ValueError:
            checks.add(name)
        else:
            raise AssertionError(name)

    for p in passes:
        A, B, y = generate(p, "amplitude", GRID)
        rows.append(profile(p, GRID, A, B, y, KAPPA, (4.08, 4.08)))
    mask = p.north < 0.
    need_reject("half_support", lambda: design(p, mask))
    need_reject("missing_pass", lambda: aggregate(rows[:2]))
    need_reject("duplicate_pass", lambda: aggregate(rows[:2]+rows[1:2]))
    need_reject("free_affine_leak", lambda: support(p.north, np.ones_like(y)))
    A[0, 0] = np.nan
    need_reject("bad_edge", lambda: profile(p, GRID, A, B, y, KAPPA, (4.08, 4.08)))
    mask = np.arange(len(p.north)) > 0
    # Pre-declared common invalid point is removed once, no replacement triples.
    keep = design(p, mask)[1]
    assert 0 not in keep.ravel()
    valid = profile(p, GRID, A, B, y, KAPPA, (4.08, 4.08), mask=mask)
    assert np.isfinite(valid.obs).all() and valid.stats["triples"] == len(keep)
    return sorted(checks)


def examples(passes):
    # Verify the independent offset construction does not prescribe two values
    # at a single (E,N) even within ±100 m forecast uncertainty.
    strips = [np.c_[p.east, p.north] for p in passes]
    distance = min(np.min(norm(a[:, None]-b, axis=2)) for i, a in enumerate(strips) for b in strips[:i])
    assert distance > 2*np.max(abs(GRID))
    win = scenario(passes, "amplitude")
    assert win["conditional_result"] == "A"
    shift = scenario(passes, "shift")
    assert shift["common_m2"][1] < 0 < shift["nominal_m2"]
    strips = scenario(passes, "strips", 0.)
    assert strips["common_m2"][0] > 0 > strips["independent_m2"][1]
    drift = scenario(passes, "drift")
    assert (2*np.pi/60)**2 < KAPPA
    assert drift["zero_shift_m2"][0] < 0 < drift["nominal_m2"]
    sensitive = {}
    for H in (3., 12.):
        snap = scenario(passes, "amplitude", H=H)
        sensitive[str(int(H))] = {k: snap[k] for k in ("nominal_m2", "independent_m2", "conditional_result")}
    return dict(amplitude=win, east_80m=shift, strips_80m_kappa0=strips, long_wave=drift,
                sensitivity=sensitive, witness=adversarial(passes), pooling=weighting(passes),
                minimum_sample_distance_between_passes_km=distance, refused=rejection(passes))
