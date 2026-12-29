"""从公开逐窗统计复核分母和反例。只聚合已归档的数值。"""
from collections import Counter
from itertools import product
from statistics import fmean, median

from sensitivity import K, require


def values(rows, field):
    return [float(row[field]) for row in rows]


def total(rows, field):
    return sum(int(row[field]) for row in rows)


def rows15(rows, **filters):
    chosen = [r for r in rows if all(r[key] == str(v) for key, v in filters.items())]
    require(tuple(int(r["k"]) for r in chosen) == K, ("incomplete slice", filters))
    return chosen


def contrast(rows, name):
    use = [r for r in rows if int(r[name+"_ok"])]
    return dict(n=len(use), wins=sum(float(r[name]) > 0 for r in use),
                avg=fmean(values(use, name)) if use else None)


def aggregate(t):
    require({n: len(a) for n, a in t.items()} ==
            {32: 15, 33: 480, 34: 240, 36: 960, 38: 360, 39: 930, 40: 75}, "public denominators")
    all_counts = {}
    a = rows15(t[32])
    for mode in ("base", "east", "west", "north", "south"):
        scores = values(a, mode+"_max_score")
        all_counts[mode] = dict(n=total(a, mode+"_n"), scored=total(a, mode+"_valid_score"),
                                passed=total(a, mode+"_pass"), best=max(scores),
                                best_k=K[scores.index(max(scores))])
    evidence = {"E032": dict(compatible=total(a, "compatible"), curves=all_counts,
                             scans=sum(i["n"] for i in all_counts.values()),
                             scored=sum(i["scored"] for i in all_counts.values()))}
    a = rows15(t[33], width_m=32, method="I")
    evidence["E033_A1_32m"] = {
        p: dict(n=total(a, p+"n"), here=total(a, p+"here_native"),
                any=total(a, p+"any_native"),
                windows=sum(int(r[p+"any_native"]) > 0 for r in a))
        for p in ("from7_a1_", "from6_a1_")}
    a = rows15(t[34], width_m=128, method="I")
    z, h = values(a, "zero_score"), values(a, "hold_score")
    change = [x-y for x, y in zip(h, z, strict=True)]
    require(max(abs(x-y) for x, y in zip(change, values(a, "delta"), strict=True)) < 1.e-10, "E034 delta")
    example = a[K.index(-3)]
    evidence["E034_128m"] = dict(
        zero=fmean(z), hold=fmean(h), paired=total(a, "common"),
        wins=sum(x > 0 for x in change), avg_delta=fmean(change),
        tau=dict(Counter(r["hold_tau"] for r in a)),
        zero_gap_m=median(values(a, "zero_gap")), hold_gap_m=median(values(a, "hold_gap")),
        k_minus3={key: float(example[key]) for key in
                  ("zero_score", "hold_score", "hold_tau", "hold_a_label", "hold_b_label", "hold_gap")})
    models = {}
    for width, model in product((128, 64), "FTGP"):
        b = rows15(t[36], width_m=width, method="I", model=model)
        models[f"{width}_{model}"] = dict(avg=fmean(values(b, "score")), n=total(b, "tested"),
                                          witnesses=[int(r["k"]) for r in b if int(r["witness"])])
    evidence["E036"] = models
    delta36 = {}
    for pair in ("TF", "GT", "PT", "GP"):
        d = {}
        for op in sorted(set(r["method"] for r in t[36])):
            left, right = (values(rows15(t[36], width_m=128, model=m, method=op), "score")
                           for m in pair)
            d[op] = [x-y for x, y in zip(left, right, strict=True)]
        wrong = max((fmean(c), op) for op, c in d.items() if op != "I")
        delta36[pair] = dict(mean=fmean(d["I"]), wins=sum(x > 0 for x in d["I"]),
                             wrong=wrong[1], wrong_mean=wrong[0])
    evidence["E036_128m_full"] = delta36
    checks = {}
    for mask in ("all", "clean", "guard"):
        a = rows15(t[38], width_m=64, method="G", mask=mask)
        checks[mask] = {r["k"]: {f: None if r[f] == "NA" else float(r[f]) for f in
                               ("n", "a_rms", "b_rms", "b_orig", "b_flat",
                                "identity_ok", "identity", "survive", "signed")}
                        for r in a if int(r["old_witness"])}
        require(sorted(map(int, checks[mask])) == models["64_G"]["witnesses"], "E038 old witnesses")
    evidence["E038_64m_G"] = checks
    support = {}
    for tag in ("CI", "HI", "JI", "KI", "CE", "CN", "HE", "HN", "JE", "JN", "CJN.old",
                "CHN.old", "CHN.D", "CHN.R"):
        a = rows15(t[39], relation=tag)
        support[tag] = dict(n=total(a, "n"), smallest=int(min(values(a, "n"))),
                            largest=int(max(values(a, "n"))), TF=contrast(a, "TF"),
                            GP=contrast(a, "GP"))
    paired = [rows15(t[39], relation="CHN."+suffix) for suffix in ("old", "D", "R")]
    good = [trio for trio in zip(*paired, strict=True) if all(int(r["TF_ok"]) for r in trio)]
    require(all(len({r["n"] for r in trio}) == 1 for trio in good), "E039 matched counts")
    support["old_north_common"] = dict(n_windows=len(good),
        means=[fmean(values(rows, "TF")) for rows in zip(*good, strict=True)],
        k_minus3=[float(row[K.index(-3)]["TF"]) for row in paired],
        k_minus3_counts=[int(row[K.index(-3)]["n"]) for row in paired])
    evidence["E039"] = support
    shifts = {}
    meds = []
    for name in ("E06", "E12", "E16", "E24", "N16"):
        a = rows15(t[40], shift=name)
        require(all(int(r["n"]) == int(r["planned"]) == 3969 and
                    int(r["edge_excluded"]) == 127 and int(r["eligible"]) == 1 for r in a), name)
        m = values(a, "median")
        shifts[name] = dict(n=total(a, "n"), shared=total(a, "shared"),
                            px=[min(values(a, "px_min")), max(values(a, "px_max"))],
                            med=median(m), under025=sum(x <= .025 for x in m),
                            under0174=sum(x <= .0174 for x in m),
                            lowest_p90=min(values(a, "p90")))
        meds.append(m)
    shifts["east_increasing"] = sum(x < y < z < w for x, y, z, w in zip(*meds[:4], strict=True))
    shifts["east_below_north"] = sum(x < y for x, y in zip(meds[2], meds[4], strict=True))
    evidence["E040"] = shifts
    return evidence
