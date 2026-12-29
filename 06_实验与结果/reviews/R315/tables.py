"""Collapse per-strip counters. Undefined union quantities stay blank."""
from source import LIGHTS, DOMAINS, SITES, require


def station_table(tables, stats, costs):
    for domain in DOMAINS:
        for site in SITES:
            r = costs[domain, site]
            cov = [c for c in tables["coverage"] if c["domain"] == domain and c["station"] == site]
            counts = {k: sum(c[k] for c in cov) for k in
                      ("q", "both", "union", "only30", "only270", "neither", "h_extra")}
            row = dict(domain=domain, site=site, **counts)
            require(row["q"] == row["union"]+row["neither"] and
                    row["union"] == row["both"]+row["only30"]+row["only270"], "Q")
            require(row["union"] == stats[domain, site, "D"]["addresses"], "coverage")
            for k in ("both_fine", "lock_D_infeasible", "lock_P_infeasible", "edit_floor_D",
                      "jump_floor_D", "max_min_radius_px", "empty_intersection_DP",
                      "empty_intersection_0.25",
                      "empty_intersection_1", "empty_intersection_4", "recover_two_different",
                      "recover_two_equal", "recover_single"):
                row[k] = r[k]
            for k in ("D_flip_in_both_fine", "edge_eligible", "edge_both_better",
                      "edge_both_better_diff_worse"):
                row[k] = r[k] if domain == "TT" else ""
            tables["limits"].append(row)
            require(stats[domain, site, "D"][0, "edit"]+stats[domain, site, "D"][1, "edit"]
                    == row["edit_floor_D"], "minimum changes")
            require(row["jump_floor_D"] == row["empty_intersection_1"], "jump count")
            require(stats[domain, site, "loc1"][0, "fine_mm_sum"] ==
                    stats[domain, site, "loc1"][1, "fine_mm_sum"] == 0., "continuous")


def collapse(tables, stats, costs):
    station_table(tables, stats, costs)
    labels = list(dict.fromkeys(key[-1] for key in stats))
    summaries = {}
    for domain in DOMAINS:
        for name in labels:
            for site in SITES:
                a = stats[domain, site, name]
                base = stats[domain, site, "own_D"]
                pc = stats[domain, site, "own_P"]
                for t, lamp in enumerate(LIGHTS):
                    n, nf = base[t, "n"], base[t, "nf"]
                    require((n, nf) == (a[t, "n"], a[t, "nf"]) and nf > 0, "stratum")
                    require(a[t, "bad"] >= a[t, "fine_bad"]+a[t, "coarse_bad"], "strata")
                    tables["pairs"].append(dict(
                        domain=domain, action=name, site=site, light=lamp, n=n, fine=nf,
                        old_gt1=base[t, "bad"], gt1=a[t, "bad"], fine_gt1=a[t, "fine_bad"],
                        old_gt1_still=a[t, "coarse_bad"], old_gt1_fine=a[t, "coarse_fine"],
                        fine_mm=a[t, "fine_mm_sum"]/nf,
                        delta_PC_mm=(a[t, "fine_mm_sum"]-pc[t, "fine_mm_sum"])/nf,
                        delta_D_mm=(a[t, "fine_mm_sum"]-base[t, "fine_mm_sum"])/nf,
                        edited=a[t, "edit"], jump_gt1px=a[t, "jump"]))
                if "addresses" in a:
                    tables["stations"].append(dict(
                        domain=domain, action=name, site=site, union=a["addresses"],
                        union_gt1=a["union_bad"], union_mm=a["union_mm_sum"]/a["addresses"],
                        both_jumped=a["double_jump"], violates_D_fine=a["viol_fine_D_addr"],
                        violates_PC_fine=a["viol_fine_P_addr"]))
                    require(sum(a[t, "n"] for t in (0, 1)) ==
                            a["addresses"] + next(r["both"] for r in tables["limits"]
                                                  if r["site"] == site and r["domain"] == domain),
                            "duplicate weights")
            rows = [r for r in tables["pairs"] if r["domain"] == domain and r["action"] == name]
            ones = [r for r in tables["stations"] if r["domain"] == domain and r["action"] == name]
            require(len(rows) == 6 and len(ones) in (0, 3), "stations")
            both = bool(ones)
            res = dict(domain=domain, action=name, answers="single" if both else "per_start")
            for k in ("n", "fine", "old_gt1", "gt1", "fine_gt1", "old_gt1_still",
                      "old_gt1_fine", "edited", "jump_gt1px"):
                res[k] = sum(r[k] for r in rows)
            res.update(fine_mean_mm=sum(r["fine_mm"] for r in rows)/6,
                       delta_PC_mm=sum(r["delta_PC_mm"] for r in rows)/6,
                       worst_PC_mm=max(r["delta_PC_mm"] for r in rows),
                       worst_D_mm=max(r["delta_D_mm"] for r in rows))
            for k in ("union", "union_gt1", "both_jumped", "violates_D_fine", "violates_PC_fine"):
                res[k] = sum(r[k] for r in ones) if ones else ""
            res["union_mm"] = (sum(stats[domain, s, name]["union_mm_sum"] for s in SITES)
                               / res["union"] if both else "")
            summaries[domain, name] = res
    for (domain, name), r in summaries.items():
        controls = [summaries[domain, c] for c in ("F", "H")]
        r["coarse_gate"] = int(10*r["gt1"] <= 3*r["old_gt1"])
        r["mean_gate"] = int(r["delta_PC_mm"] <= .1)
        r["each_gate"] = int(r["worst_PC_mm"] <= 1.)
        if r["answers"] == "single":
            r["union_gate"] = int(all(r[k] <= c[k] for k in ("union_gt1", "union_mm")
                                      for c in controls))
            r["joint"] = r["coarse_gate"]*r["mean_gate"]*r["each_gate"]*r["union_gate"]
        else:
            r["union_gate"] = r["joint"] = ""
        tables["ceiling"].append(r)
    frozen = summaries["all", "own_D"]
    require((frozen["n"], frozen["old_gt1"], frozen["fine"]) ==
            (1420202, 60121, 897069), "E059 denominators")
    for domain in DOMAINS:
        def val(a, k):
            return summaries[domain, a][k]
        for x, y in (("D", "own_D"), ("P", "own_P"), ("DP", "own_DP"), ("DPH", "own_DPH"),
                     ("DPH", "DPH_atmost1"), ("DPH", "DPH_one_edit"), ("DPH", "DPH_px"),
                     ("DP", "D"), ("DP", "P"), ("DPH", "DP"), ("DPHM", "DPH"),
                     ("DPH", "inter_DPH"), ("DPH", "DPH_only_both"),
                     ("DPHMF", "DPHM"), ("DPHMF", "F"), ("DPHMF", "H"), ("DPHMF", "M")):
            keys = ["fine_mean_mm", "gt1"]
            if val(y, "answers") == "single":
                keys += ["union_gt1", "union_mm"]
            require(all(val(x, k) <= val(y, k)+1e-11 for k in keys), (x, y))
    return summaries
