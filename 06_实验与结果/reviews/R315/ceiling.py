"""Common scalar target, fixed starts, and action spaces on the same strips."""
import numpy as np

from source import FB, LIGHTS, SITES, require


def nearest(z, actions, *, metric="depth"):
    """First feasible candidate on an exact tie. Missing entries cannot win."""
    best = np.full(z.shape, np.inf)
    pick = np.full(z.shape, np.nan)
    for d in actions:
        diff = abs(FB / d - z) if metric == "depth" else abs(d - FB / z)
        use = diff < best
        best[use] = diff[use]
        pick[use] = d[use]
    return pick


def local(raw, ref, radius):
    """Per-start projection in disparity. A projection on one interval also
    minimizes depth loss there. A union still requires a metric comparison."""
    return tuple(np.clip(ref, v-radius, v+radius) for v in raw)


def report(a, domain, site, stats, costs, buffers, examples):
    z, ref = a["z"], a["ref"]
    if z.size == 0:
        return
    d = (a["d0"], a["d1"])
    p = (a["p0"], a["p1"])
    v = tuple(np.isfinite(r) for r in d)
    e0 = tuple(abs(FB/r-z) for r in d)
    fine = [(u <= 1) & (abs(r-ref) <= 1) for u, r in zip(e0, d)]
    coarse = [u > 1 for u in e0]
    both = v[0] & v[1]
    mult = 1 + both.astype(np.int8)
    distance = np.where(both, abs(d[0]-d[1]), 0)
    D, P, DP = nearest(z, d), nearest(z, p), nearest(z, d+p)
    H, F, M = a["H"], a["F"], a["M"]
    menu = d+p+(H,)
    DPH = nearest(z, menu)
    DPHM = nearest(z, (DPH, M))
    allpick = nearest(z, (DPHM, F))
    cost = costs[domain, site]

    def give(name, answer):
        acc = stats[domain, site, name]
        shared = not isinstance(answer, tuple)

        def calc(b):
            e = abs(FB/b-z)
            if name.startswith(('loc', 'own_loc', 'cont')):
                # Inside a continuous interval choose the reference depth itself.
                e[b == ref] = 0.
            return e

        if shared:
            err = calc(answer)
            require(np.all(np.isfinite(err)), name)
            acc["addresses"] += len(z)
            acc["union_bad"] += int((err > 1).sum())
            acc["union_mm_sum"] += 1000 * err.sum()
            worsen = ((fine[0] & (err > e0[0])) | (fine[1] & (err > e0[1])))
            acc["viol_fine_D_addr"] += int(worsen.sum())
            acc["viol_fine_P_addr"] += int(((fine[0] & (err > abs(FB/p[0]-z))) |
                                            (fine[1] & (err > abs(FB/p[1]-z)))).sum())
        for t in (0, 1):
            b = answer if shared else answer[t]
            u = err if shared else calc(b)
            require(np.all(np.isfinite(u[v[t]])), name)
            g = v[t] & (u > 1)
            af = (u <= 1) & (abs(b-ref) <= 1)
            acc[t, "n"] += int(v[t].sum())
            acc[t, "bad"] += int(g.sum())
            acc[t, "nf"] += int(fine[t].sum())
            acc[t, "fine_mm_sum"] += 1000 * u[fine[t]].sum()
            acc[t, "fine_bad"] += int((fine[t] & g).sum())
            acc[t, "coarse_bad"] += int((coarse[t] & g).sum())
            acc[t, "coarse_fine"] += int((coarse[t] & af).sum())
            acc[t, "jump"] += int((abs(b-d[t]) > 1).sum())
            acc[t, "edit"] += int((v[t] & (d[t] != b)).sum())
        if shared:
            acc["double_jump"] += int(((abs(answer-d[0]) > 1) &
                                       (abs(answer-d[1]) > 1)).sum())
        return acc

    give("own_D", d)
    give("own_P", p)
    give("own_DP", tuple(nearest(z, pair) for pair in zip(d, p)))
    give("own_DPH", tuple(nearest(z, (*pair, H)) for pair in zip(d, p)))
    for name, val in (("M", M), ("F", F), ("H", H), ("D", D), ("P", P), ("DP", DP),
                      ("DPH", DPH), ("DPHM", DPHM), ("DPHMF", allpick),
                      ("DPH_px", nearest(z, menu, metric="disparity"))):
        give(name, val)
    # Requiring both starts to authorize the action differs from borrowing.
    common_d = (d[0] == d[1]) | (d[0] == p[1])
    common_p = (p[0] == d[1]) | (p[0] == p[1])
    cost["empty_intersection_DP"] += int((both & ~common_d & ~common_p).sum())
    inter = nearest(z, (H, np.where(common_d, d[0], np.nan), np.where(common_p, p[0], np.nan)))
    give("inter_DPH", np.where(both, inter, DPH))
    give("DPH_only_both", np.where(both, DPH, DP))
    # A hard no-change rule for sites with a fine start is feasible iff all
    # protected d values coincide there (assuming the originals are available).
    cost["both_fine"] += int((fine[0] & fine[1]).sum())
    cost["lock_D_infeasible"] += int((fine[0] & fine[1] & (distance != 0)).sum())
    cost["lock_P_infeasible"] += int((fine[0] & fine[1] & (p[0] != p[1])).sum())
    cost["edit_floor_D"] += int((distance > 0).sum())
    cost["jump_floor_D"] += int((distance > 2).sum())
    cost["max_min_radius_px"] = max(cost["max_min_radius_px"], distance.max()/2)
    # At most one >1px jump per address. A single valid start is free.
    opts = []
    for cand in menu:
        two = (abs(cand-d[0]) > 1) & (abs(cand-d[1]) > 1)
        opts.append(np.where(two, np.nan, cand))
    one = give("DPH_atmost1", nearest(z, opts))
    # At most one exact change means one original must remain at a double.
    give("DPH_one_edit", np.where(both, D, DPH))
    for h in (.25, 1., 4.):
        suffix = f"{h:g}"
        per = local(d, ref, h)
        give("own_loc"+suffix, per)
        common = nearest(z, per)
        give("loc"+suffix, common)
        cost["empty_intersection_"+suffix] += int((distance > 2*h).sum())
        if h == 1:
            # Under "one jump" and a singleton the second constraint is void.
            give("cont_atmost1", np.where(both, common, ref))
    require(one["double_jump"] == 0 and one["viol_fine_D_addr"] == 0, "one-jump proof")
    # A separate sharp bound for the number of changed *original records*.
    can = (abs(FB/D-z) > 1) & (abs(FB/DPH-z) <= 1)
    for key, g in (("two_different", distance > 0), ("two_equal", both & (distance == 0)),
                   ("single", ~both)):
        cost["recover_"+key] += int((can & g).sum())

    if domain != "TT":
        return
    buffers.append(dict(site=np.full(z.size, SITES.index(site), dtype=np.int8),
                        mult=mult, f0=fine[0], f1=fine[1],
                        D0=np.where(fine[0], e0[0], 0.), D1=np.where(fine[1], e0[1], 0.),
                        P0=np.where(fine[0], abs(FB/p[0]-z), 0.),
                        P1=np.where(fine[1], abs(FB/p[1]-z), 0.),
                        **{k: abs(FB/b-z) for k, b in (("M", M), ("H", H), ("F", F),
                           ("D", D), ("DP", DP), ("DPH", DPH), ("DPHF", allpick))}))
    # Choose most separated metric reversal, then first station, band and index.
    px = nearest(z, d, metric="disparity")
    reversals = (fine[0] & fine[1] & (abs(px-ref) < abs(D-ref)) &
                 (abs(FB/px-z) > abs(FB/D-z)))
    cost["D_flip_in_both_fine"] += int(reversals.sum())
    if reversals.any():
        k = np.argmax(np.where(reversals, abs(FB/px-z)-abs(FB/D-z), -1))
        example(examples, "D_flip_in_both_fine", site, "-", a, D, px, k, k)
    # Horizontal +4 edges on the same strip. Never infer contiguous x from a
    # compressed index. Quantify both ends improving but the difference worsening.
    addr = a["y"]*1936 + a["x"]
    end = np.searchsorted(addr, addr+4)
    end = np.minimum(end, len(addr)-1)
    edge = (a["y"] == a["y"][end]) & (a["x"][end] == a["x"]+4)
    after = FB/DPH-z
    for t in (0, 1):
        before = FB/p[t]-z
        valid = edge & fine[t] & fine[t][end]
        better = abs(after) < abs(before)
        improved = valid & better & better[end]
        diff = abs(after[end]-after)-abs(before[end]-before)
        worse = improved & (diff > 0)
        cost["edge_eligible"] += int(valid.sum())
        cost["edge_both_better"] += int(improved.sum())
        cost["edge_both_better_diff_worse"] += int(worse.sum())
        if worse.any():
            k = np.argmax(np.where(worse, diff, -1))
            example(examples, "edge_both_better_diff_worse", site, LIGHTS[t], a, DPH, p[t],
                    k, end[k])


def example(examples, name, site, light, a, depth_pick, other, i, j):
    rec = dict(case=name, site=site, light=light, y=int(a["y"][i]), x=int(a["x"][i]))
    for tag, k in (("a", i), ("b", j)):
        for key in ("z", "ref", "d0", "d1"):
            rec[tag+"_"+key] = a[key][k] if np.isfinite(a[key][k]) else ""
        rec[tag+"_depth_pick"] = depth_pick[k]
        rec[tag+"_other"] = other[k]
    u, v = (FB/p-a["z"] for p in (depth_pick, other))
    rec["gap_mm"] = 1000 * (abs(v[i])-abs(u[i]) if i == j else
                            abs(u[i]-u[j])-abs(v[i]-v[j]))
    if name not in examples or examples[name]["gap_mm"] < rec["gap_mm"]:
        examples[name] = rec
