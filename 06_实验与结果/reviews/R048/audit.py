"""Verify R048 on the complete set of prediction archives, then publish compact tables."""
import argparse
import csv
import io
import json
from fractions import Fraction as F

from rebuild import (HERE, CACHE, LEVELS, cohort, need, pack, published, readback, sha)
from physical import geometry, scan_check
from measure import (BASE, ALT, MAIN, METRICS, TESTS, JOINT, average, evaluate, group_result)


def win(values):
    v = list(values)
    return dict(mean_m=float(average(v)), wins=sum(x > 0 for x in v),
                ties=sum(x == 0 for x in v), losses=sum(x < 0 for x in v))


def comparisons(groups, n):
    result = {}
    for f in METRICS:
        v = [g[n+"_"+f] for g in groups]
        result[f] = win(v)
        result[f]["pass"] = sum(x >= (F(1, 200) if f == "height" else 0) for x in v)
    result["all"] = sum(g[n+"_pass"] for g in groups)
    return result


def summarize(keys, scores, n):
    rows = [scores[k][n] for k in keys]
    totals = ["recovered", "moved", "point_harm", "contrast_harm", "symmetric_harm",
              "center_harm", "cap_bad", "slope_bad"]
    record = {f: sum(a[f] for a in rows) for f in totals}
    record.update({f+"_m": float(average(a[f] for a in rows))
                   for f in METRICS + ["symmetric", "step"]})
    record["moved_fraction"] = record["moved"]/(1089*len(keys))
    record["bad_scenes"] = sum(bool(a["cap_bad"] or a["slope_bad"]) for a in rows)
    record["max_slope_excess_m"] = float(max(a["slope_excess"] for a in rows))
    record["n"] = len(keys)
    return record


def mechanism(keys, diag, groups, scores, strong):
    rows = [diag[k] for k in keys]
    group_data = dict()
    for n in ("direct", "direct1", "proposed", *ALT):
        group_data[n] = dict(
            gain_from_direct1=win(average(scores[k]["direct1"]["height"]-scores[k][n]["height"]
                                          for k in ks) for ks in strong),
            gain_over_proposed=win(average(scores[k]["proposed"]["height"]-scores[k][n]["height"]
                                          for k in ks) for ks in strong),
            all_centers=sum(g[n+"_all_centers"] for g in groups),
            h1_like=sum(g[n+"_h1_like"] for g in groups),
            feasible_groups=sum(g[n+"_physical"] for g in groups),
            overshoot_loss_m=float(average(a[n+"_loss"] for a in rows)),
            overshoots=sum(a[n+"_beyond"] for a in rows),
            ring_moves=sum(a[n+"_ring_n"] for a in rows),
            mean_center_fraction=float(average(a[n+"_ratio"] for a in rows)),
            disk_moves=sum(a[n+"_disk_n"] for a in rows),
            disk_frozen=sum(a[n+"_disk_n"] == 0 for a in rows))
    oracles = {n: dict(mean_m=float(average(g[n] for g in groups)),
                       max_m=float(max(g[n] for g in groups)),
                       impossible=sum(g[n] < F(1, 200) for g in groups))
               for n in ("oracle_vs_direct", "oracle_vs_best")}
    ablations = {n: [sum(a[n+"_"+step] for a in rows) for step in ("point", "slope", "recovered")]
                 for n in ("direct1", "direct")}
    return dict(by_method=group_data, oracle=oracles, center_by_constraints=ablations,
                scene_components={f: sum(a[f] for a in rows) for f in TESTS},
                three_pass=sum(a["height"]*a["moved"]*a["contrast"] for a in rows),
                three_only=sum(a["height"]*a["moved"]*a["contrast"]*(1-a["recovery"]) for a in rows),
                group_three_pass=sum(g["height"]*g["moved"]*g["contrast"] for g in groups),
                even_double_blocked=sum(1-a["direct_recovered"] for a in rows),
                one_blocked_two_can=sum(a["direct_recovered"]-a["recovery"] for a in rows),
                proposed_missed_possible=sum(a["direct_recovered"]-a["proposed_recovered"] for a in rows),
                double_equal_scenes=sum(a["changed"] == 0 for a in rows),
                risk_diff_direct=sum(a["risk_diff_direct"] for a in rows),
                proposed_beyond_one=sum(a["proposed_beyond_one"] for a in rows),
                proposed_below_one=sum(a["proposed_below_one"] for a in rows),
                risk_minus_direct_step_m=float(average(a["risk_step"]-a["direct_step"] for a in rows)),
                risk_minus_direct_loss_m=float(average(a["risk_loss"]-a["direct_loss"] for a in rows)),
                chopped_points=sum(a["changed"] for a in rows),
                shorter_rows=sum(a["rows_restricted"] for a in rows),
                restriction_m=float(average(a["reduced"] for a in rows)),
                direct_minus_proposed_step_m=float(average(a["two_minus_gs_step"] for a in rows)),
                direct_explains_all=sum(g["direct_height"] <= 0 and g["direct1_height"] > 0
                                        for g in groups),
                row_explains_all=sum(g["row_height"] <= 0 and g["direct1_height"] > 0
                                     for g in groups),
                proposed_better_than_one=sum(g["direct1_height"] > 0 for g in groups))


def csv_bytes(rows, *, exact=False):
    def cell(value):
        if isinstance(value, F):
            return str(value) if exact else format(float(value), ".14g")
        return value
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        need(row.keys() == rows[0].keys(), "inconsistent fields")
        writer.writerow({k: cell(v) for k, v in row.items()})
    return buf.getvalue().encode("ascii")


def emit(path, data, save):
    if save and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    need(path.read_bytes() == data, "evidence differs: " + path.name)


def main(save):
    from paired_batch.public import directory
    directory(CACHE)
    ordered, public, ledger = cohort()
    master, inp, _ = published()
    boxes = geometry(master, ordered)
    print("independent forward rebinning OK")
    scores, diag = {}, {}
    by = {(g, s["level"]): k for k, (g, s) in ordered.items()}
    for g in range(64):
        a, b = (by[g, name] for name in LEVELS[-2:])
        need(public[a] == public[b] and ledger[a] == ledger[b], "null determinism")
    for k, (g, s) in ordered.items():
        m = readback(k, ledger[k], s["initial_m"])
        scan_check(s["codes"], boxes[k], m, s["truth_m"])
        scores[k], fields = evaluate(m, s)
        diag[k] = dict(key=k, group=g, level=s["level"], **fields)
        if int(k) % 64 == 0:
            print("verified", k, flush=True)
    strong = [[by[g, n] for n in LEVELS[:4]] for g in range(64)]
    groups = [group_result(g, ks, scores, diag) for g, ks in enumerate(strong)]
    strata = {"strong": sum(strong, [])}
    for material in ("a", "b", "weak", "null"):
        strata[material] = [k for k in ordered if diag[k]["level"].startswith(material+"_")]
    counts = {f: sum(g[f] for g in groups) for f in [*TESTS, "h1", "h2"]}
    report = dict(
        study="E016", review="R048", hard_gate=True, groups=64, predictions=len(scores),
        input=inp, prediction_sha256=sha(pack(dict(schema="E016.prediction.1", dev=False,
                    job_sha256=inp["job"], image_sha256=inp["images"], predictions=ledger))),
        optimal_rows=len(scores)*len(JOINT)*33, joint_points=len(scores)*len(JOINT)*1089,
        joint_contrasts=len(scores)*len(JOINT)*198,
        passed={f: counts[f] >= 48 for f in ["h1", "h2"]}, group_counts=counts,
        h2={n: comparisons(groups, n) for n in MAIN},
        additional={n: comparisons(groups, n) for n in ALT},
        strong_diagnostics=mechanism(strata["strong"], diag, groups, scores, strong),
        strata={label: {n: summarize(ks, scores, n) for n in BASE+ALT} for label, ks in strata.items()})
    # Large exact tables are reproducible local derivatives, excluded from Git.
    trials = [dict(key=k, group=diag[k]["group"], level=diag[k]["level"], method=n, **scores[k][n])
              for k in ordered for n in BASE+ALT]
    all_rows = list(diag.values())
    exact = {"trials_exact.csv": trials, "groups_exact.csv": groups, "scenes_exact.csv": all_rows}
    report["exact_sha256"] = {}
    for name, rows in exact.items():
        data = csv_bytes(rows, exact=True)
        report["exact_sha256"][name] = sha(data)
        emit(CACHE / name, data, True)
    compact = ["key", "group", "level", "cx", "cy", "shape", "true_center",
               "height_gain", "moved_n", "contrast_gain", "recovery", "direct1_ratio",
               "direct_ratio", "proposed_ratio", "direct1_disk_n", "direct_disk_n",
               "raw15_slope_bad", "raw2_slope_bad", "raw15_cap_bad", "raw2_cap_bad",
               "rows_restricted", "min_factor", "changed", "reduced", "direct1_height",
               "proposed_height", "direct_height", "raw15_height", "raw2_height", "row_height",
               "two_minus_gs_step", "direct_loss", "proposed_loss", "row_loss",
               "direct1_point", "direct1_slope", "direct_point", "direct_slope"]
    small = [{f: row[f] for f in compact} for row in all_rows]
    for name, rows in [("groups.csv", groups), ("scenes.csv", small)]:
        data = csv_bytes(rows)
        report[name] = sha(data)
        emit(HERE / name, data, save)
    blob = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    emit(HERE / "audit.json", blob, save)
    print("audit.json", sha(blob), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--save", action="store_true", help="create missing public tables once")
    main(parser.parse_args().save)
