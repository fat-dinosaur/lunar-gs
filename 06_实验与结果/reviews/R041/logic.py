"""Rule reconstruction using only finite summaries and non-imagery chart arrays."""
from itertools import combinations
from math import hypot
from identity import METHODS, GSD, MID, N, check, exact, finite, np

HEIGHTS = [-11000, *range(-10992, 10993, 16), 11000]
AXIS = set(HEIGHTS)
INITIAL = {"plane_support", "steep_or_unstable_plane", "no_clean_winners", "singular_plane",
           "nonfinite_motion", "no_match", "empty crop"}
EXTRA = {"competitor_gap", "raw_challengers", "refined_challengers", "distinct_challengers"}
SPARSE_FAIL = {"empty_bounds", "insufficient_valid_pixels", "unprojectable_geometry",
               "height_boundary", "height_outside_bounds", "invalid_projected_center",
               "few_spatial_matches", "few_forward_rays", "line_out_of_range", "few_stable_rays",
               "few_half_rays", "inconsistent_halves", "weak_ray_support", "no_local_support",
               "scale_mismatch", "mixed_support", "large_scatter", "steep_fit", "local_line_mismatch"}


def far(a, b, height=20., line=3.):
    return abs(a["height_m"]-b["height_m"]) > height or abs(a["bias_px"]-b["bias_px"]) > line


def validate_peak(q, coarse=False):
    check(set(q) == {"height_m", "bias_px", "score"} and all(map(finite, q.values()))
          and abs(q["height_m"]) <= 11000 and abs(q["bias_px"]) <= 40 and
          abs(q["score"]) <= 1.00001, "peak fields")
    if coarse:
        check(q["height_m"] in AXIS and q["bias_px"] in range(-36, 37, 3), "coarse lattice")


def ordered(peaks, coarse):
    check(type(peaks) is list and len(peaks) <= 5, "peak list")
    for q in peaks:
        validate_peak(q, coarse)
    check(all(a["score"] >= b["score"] for a, b in zip(peaks, peaks[1:])), "peak ordering")


def mode(m):
    fields = {"status", "coarse", "refined", "n_heights", "n_evaluated"}
    c, f = m["coarse"], m["refined"]
    ordered(c, True)
    ordered(f, False)
    nh, ne = m["n_heights"], m["n_evaluated"]
    check(type(nh) is int and type(ne) is int and 0 <= nh <= ne <= 25*nh and
          len(f) <= len(c) <= min(5, ne) and bool(c) == bool(nh), "coarse counts")
    status = "no_overlap"
    if c:
        fields.update(("first_m", "last_m"))
        lo, hi = m["first_m"], m["last_m"]
        check(lo in AXIS and hi in AXIS and nh <= HEIGHTS.index(hi)-HEIGHTS.index(lo)+1
              and (lo == hi) == (nh == 1) and all(lo <= q["height_m"] <= hi for q in c),
              "searched extent")
        check(all(abs(a["height_m"]-b["height_m"]) >= 120 or abs(a["bias_px"]-b["bias_px"]) >= 12
                  for a, b in combinations(c, 2)), "coarse suppression")
        check(all(any(not far(q, v, 40., 4.) for q in c) for v in f), "detached fine peak")
        status = "no_refinement"
    if f:
        fields.update(("gap", "edge_m"))
        q = f[0]
        edge = min(q["height_m"]-lo, hi-q["height_m"])
        gap = q["score"]-(f[1]["score"] if len(f) > 1 else -1.)
        check(finite(m["gap"]) and finite(m["edge_m"]) and edge == m["edge_m"] and gap == m["gap"],
              "edge or gap")
        limits = [(edge < 64, "height_limit"), (abs(q["bias_px"]) >= 35, "line_limit"),
                  (q["score"] < .38, "weak"), (gap < .075, "ambiguous")]
        status = next((why for bad, why in limits if bad), "ok")
    check(set(m) == fields and m["status"] == status, "mode decision")
    return f[0] if status == "ok" and len(f) > 1 else None


def challenge(q, r):
    raw, fine = r["raw_challengers"], r["refined_challengers"]
    ordered(raw, True)
    check(len(raw) == len(fine) and len({(x["height_m"], x["bias_px"]) for x in raw}) == len(raw),
          "challenger list")
    rivals = []
    for a, b in zip(raw, fine):
        check(far(a, q), "challenger too close")
        if b is not None:
            validate_peak(b)
            check(not far(a, b, 40, 4), "challenger refinement")
            if far(b, q):
                rivals.append(b)
    distinct = []
    for v in sorted(rivals, key=lambda t: -t["score"]):
        if all(far(v, old) for old in distinct):
            distinct.append(v)
    exact(r["distinct_challengers"], distinct, "distinct rivals")
    delta = q["score"]-distinct[0]["score"] if distinct else None
    check(r["competitor_gap"] == delta and (delta is None or finite(r["competitor_gap"])), "veto gap")
    return "unresolved_competition" if delta is None else "local_competitor" if delta < .075 else "ok"


def sparse(s, q):
    status = s["status"]
    # The approved 64-pixel intervals are not in the image-only receipt.
    check(type(s["support"]) is int and type(s["diagnostics"]) is dict, "sparse record")
    if status != "ok":
        check(status in SPARSE_FAIL and s["support"] == 0 and
              all(s[k] is None for k in ("height_m", "bias_px", "row_bias_px")) and
              s["comparison"] == "unavailable" and not {"plane_fit", "strip_xy", "interval_index"} & set(s),
              "sparse refusal")
        return
    h, i, fit, meta = s["height_m"], s["interval_index"], s["plane_fit"], s["diagnostics"]
    check(type(i) is int and i >= 0 and finite(h)
          and finite(s["bias_px"]) and s["bias_px"] == s["row_bias_px"] and h == fit["plane_intercept_m"]
          and s["support"] == fit["n"] >= 8, "sparse solution")
    first = next((f for f in meta["fits"] if f["supported"]), None)
    exact(first, {k: v for k, v in fit.items() if k != "plane_intercept_m"}, "sparse fallback")
    check(fit["status"] == "ok" and fit["supported"] is True and fit["quadrants"] >= 3
          and fit["nearest_m"] <= 160 and fit["radius_m"] == meta["selected_radius_m"]
          and fit["residual_gap_m"] <= 20 and fit["median_abs_m"] <= 12 and fit["p75_abs_m"] <= 24
          and fit["nmad_m"] <= 12 and hypot(*fit["gradient_en"]) <= 1+1e-12
          and abs(fit["line_med_px"]) <= .75 and meta.get("next_radius_difference_m", 0.) <= 25,
          "sparse support")
    check(len(s["strip_xy"]) == 2 and all(24 <= u < 5023 and 0 <= v < 399 for u, v in s["strip_xy"]),
          "sparse center")
    label = "unavailable" if q is None else "conflict" if far(s, q, 30., 1.5) else "consistent"
    check(label == s["comparison"], "sparse comparison")


def decide(result):
    modes = result["modes"]
    check(set(modes) == {"balanced", "intensity"}, "mode inventory")
    a, b = mode(modes["intensity"]), mode(modes["balanced"])
    selected = None
    fields = {"modes", "chosen", "sparse", "status"}
    if b is None:
        code = modes["balanced"]["status"]
        if code == "ok":
            code = "no_competitor"
    elif a and far(a, b, 40., 4.):
        code = "conflict"
    else:
        fields |= EXTRA
        code = challenge(b, result)
        if code == "ok":
            selected = b
            if result["status"] in INITIAL:
                code = result["status"]
            else:
                fields.add("counts")
    exact(result["chosen"], selected, "dense substitution or fallback")
    check(result["status"] == code and set(result) == fields, "decision or stale fields")
    sparse(result["sparse"], selected if code == "ok" else None)
    return "mapped" if code == "ok" else "initial" if code in INITIAL else "search"


Y, X = np.indices((N, N))
E, S = (X-MID)*GSD, (Y-MID)*GSD
XY = np.stack((X, Y), axis=-1)


def directed(z, ref, slopes):
    # Unfold the four cyclic triples explicitly. An incomplete fourth vertex
    # does not excuse the reversal of any finite triangle.
    xy = XY+slopes*((z-ref)/GSD)[None, :, :, None]
    inside = np.all((xy >= 0) & (xy <= N-1), axis=(0, 3))
    corners = [xy[:, :-1, :-1], xy[:, :-1, 1:], xy[:, 1:, 1:], xy[:, 1:, :-1]]
    flipped = np.zeros((N-1, N-1), bool)
    for i in range(4):
        u = corners[(i+1) % 4]-corners[i]
        v = corners[i-1]-corners[i]
        area = u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
        flipped |= ((area <= 0) & np.isfinite(area)).any(0)
    for y, x in ((0, 0), (1, 0), (0, 1), (1, 1)):
        inside[y:y+N-1, x:x+N-1] &= ~flipped
    return inside, int(flipped.sum())


def initial(a, h):
    z, peak, gap = a["raw"]-h, a["peak"], a["gap"]
    valid = np.isfinite(z)
    check(all(np.isfinite(a[k]).all() for k in ("peak", "gap", "plane", "slopes", "plane_offset_es"))
          and (gap >= 0).all() and np.all((peak[valid] > .2) & (abs(z[valid]) <= 79.000001))
          and not np.any(gap[~valid] != 0), "raw winners")
    select = valid & (peak >= .45) & (gap >= .05) & (np.hypot(E, S) <= 90)
    count = int(select.sum())
    check(count >= 500, "insufficient plane")
    design = np.stack((np.ones(count), E[select], S[select]), axis=1)
    obs = z[select]
    beta = np.array([np.median(obs), 0., 0.])
    quality = peak[select]*np.sqrt(np.minimum(gap[select]*5., 1.))
    for _ in range(8):
        r = obs-design@beta
        w = quality/np.hypot(1., r/max(2., 2.9652*np.median(abs(r))))
        beta = np.linalg.lstsq(design*w[:, None], obs*w, rcond=None)[0]
    plane = beta[0]+beta[1]*E+beta[2]*S
    err = max(abs(plane+h-a["plane"]).max(), abs(beta-a["plane_offset_es"]).max())
    check(err < 1e-8 and hypot(*beta[1:]) <= .800000001, "plane fit")
    # Re-derive the filter using an order statistic of the distinct finite neighbors.
    residual = z-plane
    good = valid & (abs(residual) <= 59) & (peak >= .32) & (gap >= .025)
    padded = np.pad(np.where(good, residual, np.inf), 2, constant_values=np.inf)
    ordered = np.sort(np.stack([padded[i:i+N, j:j+N] for i in range(5) for j in range(5)]), axis=0)
    size = np.isfinite(ordered).sum(axis=0)
    median = .5*(ordered[(size-1)//2, Y, X]+ordered[size//2, Y, X])
    keep = good & (size >= 16) & (abs(residual-median) <= 5.)
    raw = np.where(keep, residual, np.nan)
    check(keep.any() and np.allclose(raw, a["residual_init_m"], atol=1e-8, rtol=0., equal_nan=True)
          and np.allclose(raw+a["plane"], a["stereo"], atol=1e-8, rtol=0., equal_nan=True), "filter")
    return keep, dict(plane_samples=count, plane_error_m=float(err), candidates=int(good.sum()),
                      clean=int(keep.sum()))


def audit_maps(a, result):
    have, audit = initial(a, result["chosen"]["height_m"])
    active = a["gs_valid"]
    motion = a["slopes"]
    uv = XY+motion*(a["residual_init_m"]/GSD)[None, :, :, None]
    safe = np.all(abs(uv-MID)+abs(motion)*(2.5/GSD) <= MID-1+5e-5, axis=(0, 3))
    leverage = np.linalg.norm(motion[0]-motion[1], axis=-1)
    check(not np.any(active & (~have | ~safe | (leverage < 1.99e-5))), "impossible active set")
    common = have.copy()
    counts = {"stereo": int(have.sum())}
    reverse, unchecked = {}, {}
    for k in METHODS[1:]:
        a_k = a[k]
        # Strict delivery rule, even though the solver wrapper alone permits a subset.
        check(np.array_equal(np.isfinite(a_k), have), k+" finite domain")
        inside, reverse[k] = directed(a_k, a["plane"], motion)
        check(np.array_equal(inside, a[k+"_inside"]), k+" orientation")
        if k in METHODS[:6]:
            common &= inside
            counts[k+"_inside"] = int(inside.sum())
        if k == "stereo":
            continue
        delta = abs(a_k-a["stereo"])
        check(np.max(delta[have]) <= 2.501, k+" update")
        if k in METHODS[6:]:
            continue
        valid, usable, coverage = (a[k+"_"+f] for f in ("valid", "usable", "coverage"))
        check(np.array_equal(valid, active) and np.all((coverage >= 0) & (coverage <= 1))
              and not np.any(usable & (~active | (coverage < np.float32(.9)))), k+" flags")
        check(not np.any(delta[have & ~active] > 1e-9)
              and np.max(abs(a_k[have]-a["plane"][have])) <= 60.00001, k+" trust region")
        counts[k] = int(usable.sum())
        common &= usable
        unchecked[k] = int(np.sum(active & (coverage >= np.float32(.9)) & ~usable))
    fixed = active & have
    common6 = common.copy()
    # Count each additional exclusion even if several methods exclude the same node.
    removed = {}
    for k in METHODS[6:]:
        valid = a[k+"_inside"] & np.isfinite(a[k])
        removed[k] = int(np.sum(common6 & ~valid))
        common &= valid
    check(np.array_equal(common, a["common"]) and np.array_equal(fixed, a["fixed"]) and
          np.array_equal(common6, a["common6"]) and not (common6 & ~fixed).any(), "shared domains")
    counts.update(common=int(common.sum()), fixed=int(fixed.sum()))
    exact(result["counts"], counts, "mask counts")
    grids = {k: adjacency(a[k]) for k in ("fixed", "common6", "common")}
    return dict(initial=audit, reversed_cells=reverse, counts=counts,
                above_coverage_not_usable=unchecked, lost_by_method=removed,
                lost_cells=int((common6 & ~common).sum()), adjacency=grids)


def adjacency(m):
    """All non-wrapping grid bonds and all complete P1 cells. No window subsampling."""
    nw, ne, sw, se = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
    return dict(nodes=int(m.sum()), east=int((m[:, 1:] & m[:, :-1]).sum()),
                south=int((m[1:] & m[:-1]).sum()), nw_se=int((nw & se).sum()),
                ne_sw=int((ne & sw).sum()), full_cells=int((nw & ne & sw & se).sum()))
