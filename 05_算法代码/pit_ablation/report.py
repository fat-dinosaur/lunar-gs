"""Paired contrasts. Losses are at discrete winners, depths are refined."""
import numpy as np

M = ("splat", "tangent", "transport", "ray_light")
EXT = ("zero", "corr", "height_geom", "height", "splat_geom")
TOL = 1.e-9


def sign(v, tol=TOL):
    return (v > tol).astype(int)-(v < -tol).astype(int)


def counts(gain):
    s = sign(gain)
    return [int((s == j).sum()) for j in (1, 0, -1)]


def depths(rows):
    return np.array([[r[m+"_depth"]-r["truth_m"] for r in rows] for m in M])


def effect(rows):
    error = np.abs(depths(rows))
    delta = error[:-1]-error[1:]
    a, b, c = delta.mean(axis=1)
    return dict(n=len(rows), mae_m=[float(v) for v in error.mean(axis=1)],
                net_mm=[float(1000.*v) for v in (a, b, c)],
                fraction=float(a/(a+b)) if abs(a+b) > TOL else None)


def world_stats(rows):
    signed = depths(rows)
    error = abs(signed)
    v = signed + np.array([r["truth_m"] for r in rows])
    gains = error[:-1]-error[1:]
    groups = np.array([r["group"] for r in rows])
    overall = effect(rows)
    subgroup = [effect([r for r in rows if r["group"] == g]) for g in range(8)]
    by_group = np.stack([gains[:, groups == g].mean(axis=1) for g in range(8)], axis=1)
    comparisons = {}
    for i, (a, b) in enumerate(zip(M[:-1], M[1:], strict=True)):
        d = gains[i]
        obj = np.array([r[a+"_loss"]-r[b+"_loss"] for r in rows])
        k = int(np.argmin(d))
        worst = {key: rows[k][key] for key in ("group", "law", "rotate", "noise")}
        info = dict(wtl=counts(d), group_wtl=counts(by_group[i]),
                    mm_better=int((d >= .001).sum()), mm_worse=int((d <= -.001).sum()),
                    min_net_mm=float(1000.*d.min()), max_net_mm=float(1000.*d.max()), worst=worst,
                    winner_changes=sum(r[a+"_index"] != r[b+"_index"] for r in rows),
                    sign_flips=int((sign(v[i])*sign(v[i+1]) < 0).sum()),
                    truth_crossings=int((sign(signed[i])*sign(signed[i+1]) < 0).sum()),
                    lower_cost_worse=int(((obj > 1.e-12) & (d < -TOL)).sum()),
                    higher_cost_better=int(((obj < -1.e-12) & (d > TOL)).sum()))
        comparisons[a+"_to_"+b] = info
    compare = sign(gains[0])*sign(gains[1])
    undo = sign(gains[0])*sign(error[0]-error[2])
    return dict(**overall, groups=subgroup, except0=effect([r for r in rows if r["group"]]),
                adjacent_reversals=int((compare < 0).sum()), net_reversals=int((undo < 0).sum()),
                comparisons=comparisons,
                external_mae_m={m: float(np.mean([abs(r[m+"_depth"]-r["truth_m"]) for r in rows]))
                                for m in EXT},
                strata={k+"="+str(t): effect([r for r in rows if r[k] == t])
                        for k in ("law", "rotate", "noise") for t in sorted({r[k] for r in rows})})


def localization(rows):
    def rms(k):
        return float(np.sqrt(np.mean([r[k]**2 for r in rows])))
    values = {}
    for m in M[:3]:
        stem = "center" if m == "splat" else m
        near = np.array([r["near_mass"] for r in rows])
        values[m] = dict(rms_m=rms(stem+"_rms"), peak_m=max(r[stem+"_max"] for r in rows),
                         near_rms_m=float(np.sqrt(np.average(
                             [r[stem+"_near_rms"]**2 for r in rows], weights=near))))
    values.update(worse=float(np.mean([r["worse"] for r in rows])),
                  worse_um=float(np.mean([r["worse_um"] for r in rows])),
                  max_harm_m=max(r["harm_max"] for r in rows))
    return values


def summarize(rows, geo):
    if len(rows) != 192 or len(geo) != 528:
        raise ValueError("incomplete")
    sets = {w: [r for r in rows if r["world"] == w] for w in "PMF"}
    return dict(order=list(M), worlds={w: effect(rs) for w, rs in sets.items()},
                details={w: world_stats(rs) for w, rs in sets.items()},
                localization={"all": localization(geo), **{
                    str(k): localization([r for r in geo if r["index"] == k]) for k in (0, 8, 24, 32)}},
                geometry_min={k: min(r[k] for r in geo) for k in ("coverage_min", "sigma_min", "det_min")},
                geometry_max={k: max(r[k] for r in geo) for k in
                              ("dc_max", "sub_dc_max", "cond_j_max", "stretch_max", "max_r_sigma")},
                solver={m: dict(edge=sum(r[m+"_edge"] for r in rows),
                                min_gap=min(r[m+"_gap"] for r in rows),
                                min_curvature=min(r[m+"_curvature"] for r in rows if not r[m+"_edge"]),
                                max_out=max(r[m+"_out"] for r in rows),
                                max_normal=max(r[m+"_normal"] for r in rows)) for m in M})
