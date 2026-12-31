"""八臂事后故障分解。只比较已经点名并且冻结的材料及槽位，不产生排序或新选择。"""
import evidence as e
from evidence import np
import physical


def dist(x):
    return np.quantile(x, [.5, .95, .99, .999, 1.]).tolist() if x.size else []


def impact(d, role, rows, lookup):
    def rec(r, which="slot"):
        return lookup[f"{r['anchor']}-{r[which]}"]

    records = [rec(r) for r in rows]
    named = [rec(r) for r in e.load(d.lock/role/"trace.json") if "slot" in r]
    exams = [(rec(r), rec(r, "far_slot")) for r in rows if r.get("far_slot") is not None]
    pairs = list(zip(records, records[1:]))
    tol = 1.e-8

    def certain(a, b):
        return a["upper"]+tol < b["fixed"]-b["rounding"]

    def flips(pairs):
        return sum(a["fixed"]+tol < b["fixed"] for a, b in pairs)

    def count(records):
        return dict(total=len(records), changed=sum(q["affected"] > 0 for q in records),
                    fit_changed=sum(q["fit_changed"] > 0 for q in records),
                    incompatible=sum(q["incompatible"] for q in records),
                    positive_to_negative=sum(q["recorded"] > 0 and q["fixed"] < -tol for q in records))

    stats = dict(named=count(named), written=count(records),
                 new_z_repeat=len(records)-len(set(q["z"] for q in records)),
                 old_equal_z=sum(q["equal_z_old"] > 0 for q in records),
                 single_max=max((q["max_single"] for q in records), default=0.),
                 fixed_adjacent_reversals=flips(pairs),
                 bounded_adjacent_reversals=sum(certain(a, b) for a, b in pairs),
                 fixed_far_better=flips(exams))
    if role == "joint":
        # 比较所有同锚、已在某角色 trace 出现的候选，禁止重新取峰。
        competing = [(a, b) for a in records for b in lookup.values()
                     if a["anchor"] == b["anchor"] and a["slot"] != b["slot"]]
        witnesses = [(a, b) for a, b in competing if certain(a, b)]
        stats["other_slot_pairs"] = len(competing)
        stats["inconsistent_pairs"] = len(witnesses)
        stats["inconsistent_anchors"] = len({a["anchor"] for a, b in witnesses})
        def brief(x):
            return {k: x[k] for k in ("anchor", "slot", "recorded", "fixed", "upper", "rounding")}
        stats["order_certificates"] = [[brief(a), brief(b)] for a, b in pairs if certain(a, b)]
        stats["peak_certificates"] = [[brief(a), brief(b)] for a, b in witnesses]
    return stats


def ray_check(d, role, state, rows, point, oldimage, ref):
    eye, v, u = point
    chain, value = physical.ray(d.k, state, eye, u, v)
    old, background = physical.ray(d.k, d.old, eye, u, v)
    e.put(d.out/("chain_"+role+".json"), dict(eye=eye, u=u, v=v, events=chain))
    new = [r for r in chain if r["index"] >= d.n]
    e.need(new and abs(value-ref) < 1.e-10, "third ray")
    end = float(np.prod([1-r["opacity"] for r in old]))
    # 独立按旧层条件增量计算真实值与错落到尾后的值。
    C = E = background
    U = 1.
    cuts = []
    for r in new:
        old_front = [o for o in old if o["z"] <= r["z"]]
        T = float(np.prod([1-o["opacity"] for o in old_front]))
        B = old_front[-1]["behind"] if old_front else background
        a, c = r["opacity"], r["gray"]
        C += U*T*a*(c-B)
        E += U*end*a*c
        U *= 1-a
        row = rows[r["index"]-d.n]
        cuts.append(dict(anchor=row["anchor"], slot=row["slot"], order=row["order"],
                         old_in_front=len(old_front), old_behind=len(old)-len(old_front),
                         T=T, B=B, effective_alpha=a, gray=c))
    e.need(abs(C-value) < 1.e-10 and abs(E-oldimage) < 1.e-10, "ray decomposition")
    return dict(eye=eye, u=u, v=v, old=background, new=cuts, T_end=end,
                sealed=oldimage, full=ref, physical=C, tail_model=E)


def report(d):
    cache = e.load(d.out/"locked/summary.json")
    third = e.load(d.out/"canvas/stats.json")
    table = cache["queries"]
    for q in table.values():
        e.need(q["upper"]+1.e-8 >= q["fixed"], "interval")
    allq = list(table.values())
    facts = dict(count=len(table), pixel_type=sorted({q["pixel_type"] for q in allq}),
                 max_old_gain_gap=max(q["gain_gap"] for q in allq),
                 affected=sum(q["affected"] > 0 for q in allq),
                 material_exclusions=sum(q["incompatible"] for q in allq))
    for key in ("wrap", "qcount", "changed_safe", "false_found", "fit_changed"):
        facts[key] = sum(q[key] for q in allq)
    e.need(facts["changed_safe"] == facts["false_found"] == 0, "different overflow symptom")
    rows = {}
    cutoff = (2**31-1)//(d.n+1)
    for role in e.ARMS:
        state, trace, fast = d.fixed(role)
        t = e.arrays(d.out/"canvas"/(role+".npz"), ["third", "ref", "layers"])
        p = e.arrays(d.out/"locked"/(role+".npz"), ["wide", "original"])
        err = abs(fast-t["ref"])
        big = err > 1.e-7
        hit = t["layers"] > 0
        peak = tuple(map(int, np.unravel_index(err.argmax(), err.shape)))
        data = dict(A_equal=bool(np.array_equal(fast, p["original"])),
                    B_within=bool(err.max() <= 1.e-7),
                    full=third[role], changed=int((err != 0).sum()),
                    per_eye_nonzero=(err != 0).sum((1, 2)).tolist(),
                    affected_pixels=int(hit.sum()), q_all=dist(err), q_support=dist(err[hit]),
                    q_over=dist(err[big]), max_eye_v_u=peak, over_safe=int(big.ravel()[:cutoff+1].sum()),
                    wide_vs_ref=float(abs(p["wide"]-t["ref"]).max()),
                    wide_vs_third=float(abs(p["wide"]-t["third"]).max()),
                    local=impact(d, role, trace, table))
        if big.any():
            data["first_eye_v_u"] = np.argwhere(big)[0].tolist()
            data["ray"] = ray_check(d, role, state, trace, peak, fast[peak], t["ref"][peak])
            e.need(data["over_safe"] == 0, "unexplained safe pixel")
        boundary = np.flatnonzero(big)
        np.savez(d.out/("positions_"+role+".npz"), p=boundary, diff=(fast-t["ref"]).ravel()[boundary])
        rows[role] = data
        print(role, data["A_equal"], data["B_within"], data["wide_vs_third"], data["local"]["written"])
    e.put(d.out/"results.json", dict(seal=d.seal, events=cache["unique"], billed=cache["events"],
                                     max_safe=cutoff, queries=facts, arms=rows))
    print(e.check())


if __name__ == "__main__":
    report(e.open_data())
