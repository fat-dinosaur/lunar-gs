"""Reconcile E001 v1 and quantify selection. Frozen raw fits, no parameter search."""
import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
from math import isclose
from pathlib import Path
from statistics import fmean, median

import numpy as np

from rebuild import FIELDS, GS, Key, METHODS, depth, gate, reconstruct, require


def avg(values):
    keep = [v for v in values if v is not None]
    return fmean(keep) if keep else None


def close(actual, expected, field):
    if isinstance(expected, float):
        ok = actual is not None and isclose(actual, expected, abs_tol=2e-11, rel_tol=6e-12)
    else:
        ok = actual == expected
    require(ok, f"summary {field}: {actual} != {expected}")


def groups(cases, selectors):
    out = defaultdict(dict)
    for key, item in cases.items():
        out[tuple(getattr(key, s) for s in selectors)][key] = item
    return out


def common_loss(v, method):
    return v["rows"][method]["depth_ae_m"]


def own_loss(v, method):
    h = v["own"][method]
    return None if h is None else abs(h - v["full_ref"])


def cluster_stats(pairs):
    """Input is (texture, diameter, left loss, right loss), before exclusions."""
    found, by_seed = set(), defaultdict(list)
    for seed, d, left, right in pairs:
        require((seed, d) not in found, "repeated texture/diameter")
        found.add((seed, d))
        if left is not None and right is not None:
            by_seed[seed].append((left, right))
    if not by_seed:
        return dict(n_pairs=0, n_textures=0)
    means = [[fmean(values) for values in zip(*by_seed[s])] for s in sorted(by_seed)]
    diffs = [b-a for a, b in means]
    n = len(diffs)
    lo = hi = None
    if n >= 2:
        ix = np.random.default_rng(606).integers(n, size=(10_000, n))
        draws = np.asarray(diffs)[ix].mean(axis=1)
        lo, hi = map(float, np.percentile(draws, [2.5, 97.5]))
    leave = [(sum(diffs)-v)/(n-1) for v in diffs] if n > 1 else []
    row_diffs = [b-a for pairs in by_seed.values() for a, b in pairs]
    return dict(n_pairs=len(row_diffs), n_textures=n,
                left_m=fmean(a for a, _ in means), right_m=fmean(b for _, b in means),
                delta_m=fmean(diffs), low_m=lo, high_m=hi, median_delta_m=median(diffs),
                pair_weighted_m=fmean(row_diffs), textures_better=sum(d < 0 for d in diffs),
                pairs_better=sum(d < 0 for d in row_diffs),
                loo_min_m=min(leave, default=None), loo_max_m=max(leave, default=None))


def paired(cases, candidate="median", strict=False, full_reference=False):
    def loss(v, m):
        return own_loss(v, m) if full_reference else common_loss(v, m)
    return cluster_stats((k.texture, k.diameter_m, loss(v, "mean"), loss(v, candidate))
                         for k, v in cases.items()
                         if not strict or v["rows"]["mean"]["strict_status"] == "ok")


def reconcile(first, primary, summary, stability, n):
    """Verify both aggregation tables, all bootstrap summaries and repeat denominators."""
    require(summary["n_rows"] == n*len(METHODS) and summary["n_fits"] == n, "summary size")
    for name, selectors in (("by_kind", ("kind", "views")),
                            ("by_size", ("kind", "views", "diameter_m"))):
        expected = groups(first, selectors)
        actual = {tuple(r[s] for s in selectors) + (r["method"],): r for r in summary[name]}
        require(len(actual) == len(summary[name]) == len(expected)*len(METHODS), name)
        for key, sub in expected.items():
            for method in METHODS:
                values = [v["rows"][method] for v in sub.values()]
                row = actual[key + (method,)]
                for f in FIELDS:
                    close(row[f], avg(v[f] for v in values), (key, method, f))
                close(row["n"], len(values), "group size")
                close(row["measured"], sum(v["measured"] for v in values), "measured count")
                close(row["strict"], sum(v["strict_status"] == "ok" for v in values), "strict")
    for target, name, strict in ((summary["primary"], "median", False),
                                 (summary["primary_strict"], "median", True),
                                 *((summary["secondary"][m], m, False)
                                   for m in ("mode", "sweep", "zero"))):
        expected = paired(primary, name, strict)
        require(target["baseline"] == "mean" and target["candidate"] == name, "direction")
        for f in ("n_textures", "n_pairs", "delta_m", "low_m", "high_m"):
            close(target[f], expected[f], (name, strict, f))
    for kind in "PMF":
        for method in GS:
            ranges = [r[method + "_range_m"] for r in stability
                      if r["kind"] == kind and r["n_measured"] == 3]
            close(summary["median_init_range_m"][kind + "_" + method], median(ranges), "range")


def wide_rows(primary):
    result = []
    for key, v in primary.items():
        a, b, s = (v["rows"][name] for name in ("mean", "median", "sweep"))
        ready = a["measured"]
        result.append(dict(texture=key.texture, diameter_m=key.diameter_m,
                           n_target=v["mask"].size, n_common=a["n_common"],
                           floor=a["n_floor"], floor_target=v["floor"],
                           rim=a["n_rim"], rim_target=v["rim"],
                           measured=ready, strict=a["strict_status"],
                           full_truth_m=v["full_ref"], common_truth_m=a["truth_m"],
                           mean_m=a["depth_m"], median_m=b["depth_m"],
                           mean_ae_m=a["depth_ae_m"], median_ae_m=b["depth_ae_m"],
                           delta_m=b["depth_ae_m"]-a["depth_ae_m"] if ready else None,
                           sweep_common_ae_m=s["depth_ae_m"], sweep_own_ae_m=own_loss(v, "sweep"),
                           mean_grid_mae_m=a["mae_m"], median_grid_mae_m=b["mae_m"],
                           image_rmse=a["image_rmse"], inner_rmse=v["inner_rmse"]))
    return result


def group_row(group, view, label, d):
    cases = list(group.values())
    measured = [v for v in cases if v["rows"]["mean"]["measured"]]
    n = len(cases)
    result = dict(kind=label, views=view, diameter_m=d, planned=n, measured=len(measured),
                  strict=sum(v["rows"]["mean"]["strict_status"] == "ok" for v in cases))
    for zone in ("floor", "rim"):
        result[zone + "_coverage"] = (sum(v["rows"]["mean"]["n_"+zone] for v in cases)
                                     / sum(v[zone] for v in cases))
    result["grid_coverage"] = fmean(v["mask"].mean() for v in cases)
    result["image_rmse"] = fmean(v["rows"]["mean"]["image_rmse"] for v in cases)
    result["interior_rmse"] = fmean(v["inner_rmse"] for v in cases)
    result["outer_col_sse_share"] = fmean(v["outer_col_share"] for v in cases)
    result["ref_m"] = avg(v["rows"]["mean"]["truth_m"] for v in measured)
    for method in ("mean", "median", "sweep", "zero"):
        rows = [v["rows"][method] for v in cases]
        result[method+"_m"] = avg(r["depth_m"] for r in rows)
        result[method+"_ae_m"] = avg(r["depth_ae_m"] for r in rows)
        result[method+"_grid_mae_m"] = avg(r["mae_m"] for r in rows)
        result[method+"_slope_mae_deg"] = avg(r["slope_mae_deg"] for r in rows)
    result["sweep_edge_fraction"] = avg(v["rows"]["sweep"]["edge_fraction"] for v in cases)
    result["sweep_own_ae_m"] = avg(own_loss(v, "sweep") for v in cases)
    result["zero_own_ae_m"] = avg(own_loss(v, "zero") for v in cases)
    result["median_nonpositive"] = sum(v["rows"]["median"]["depth_m"] <= 0 for v in measured)
    return result


def common_contrast(items, frac):
    """Re-score selected cases on the intersection across views or scene types."""
    mask = np.logical_and.reduce([v["mask"] for v in items])
    pairs = []
    for v in items:
        regions = v["zones"]
        if gate(regions, mask, frac)[0]:
            ref = depth(v["gt"], regions, mask)
            pairs.append(tuple(abs(depth(v["maps"][m], regions, mask)-ref)
                               for m in ("mean", "median")))
        else:
            pairs.append((None, None))
    return pairs


def matched(first, cfg, by):
    labels = cfg["views"] if by == "views" else cfg["kinds"]
    collection = {label: [] for label in labels}
    for seed, d in groups(first, ("texture", "diameter_m")):
        items = [first[Key(seed, label if by == "views" else "wide", d,
                           label if by == "kind" else "P", cfg["fits"][0])]
                 for label in labels]
        scores = common_contrast(items, cfg["require_region_fraction"])
        for label, pair in zip(labels, scores, strict=True):
            collection[label].append((seed, d, *pair))
    return {label: cluster_stats(rows) for label, rows in collection.items()}


def contrasts(first, primary, cfg):
    output = []

    def add(name, values, candidate="median"):
        output.append(dict(comparison=name, left="mean", right=candidate, **values))

    add("primary_available", paired(primary))
    add("primary_strict", paired(primary, strict=True))
    add("available_full_truth", paired(primary, full_reference=True))
    for method in ("mode", "sweep", "zero"):
        add("primary_other", paired(primary, method), method)
    by_texture = groups(primary, ("texture",))
    for sizes in (set(cfg["diameter_m"]), {8, 16}):
        sub = {}
        for entries in by_texture.values():
            selected = {k: v for k, v in entries.items() if k.diameter_m in sizes
                        and v["rows"]["mean"]["measured"]}
            if len(selected) == len(sizes):
                sub.update(selected)
        add("complete_" + "_".join(map(str, sorted(sizes))), paired(sub))
    for status in ("sparse", "low_coverage"):
        weak = {k: v for k, v in primary.items() if v["rows"]["mean"]["strict_status"] == status}
        add("retained_but_" + status, paired(weak))
    for (d,), sub in groups(primary, ("diameter_m",)).items():
        add(f"d{d}", paired(sub))
        add(f"d{d}_strict", paired(sub, strict=True))
    for (kind, view), sub in groups(first, ("kind", "views")).items():
        add(f"{kind}_{view}_available", paired(sub))
    for name, val in matched(first, cfg, "views").items():
        add("P_same_view_support_" + name, val)
    for label, val in matched(first, cfg, "kind").items():
        add("wide_same_kind_support_" + label, val)
    return output


def init_analysis(cfg, data):
    result = []
    subset = {k: v for k, v in data.items()
              if k.views in cfg["repeats_for"] and k.diameter_m == cfg["repeat_diameter_m"]}
    for (s, kind), cases in groups(subset, ("texture", "kind")).items():
        items = [cases[Key(s, "wide", 8, kind, f)] for f in cfg["fits"]]
        masks = [v["mask"] for v in items]
        inter = np.logical_and.reduce(masks)
        changed = np.logical_or.reduce(masks) ^ inter
        valid = [bool(v["rows"]["mean"]["measured"]) for v in items]
        complete = all(valid)
        common = common_contrast(items, cfg["require_region_fraction"])
        comparable = common[0][0] is not None
        row = dict(texture=s, kind=kind, n_measured=sum(valid),
                   n_strict=sum(v["rows"]["mean"]["strict_status"] == "ok" for v in items),
                   status_11_41_73="".join("Y" if status else "N" for status in valid),
                   changed_grid=int(changed.sum()), changed_floor=int(changed[items[0]["zones"][0]].sum()),
                   inter_measured=int(comparable),
                   image_rmse_range=float(np.ptp([v["rows"]["mean"]["image_rmse"] for v in items])))
        for name in GS:
            row[name+"_range_m"] = (float(np.ptp([v["rows"][name]["depth_m"] for v in items]))
                                     if complete else None)
            grid_range = np.ptp([v["maps"][name][inter].astype(float) for v in items], axis=0)
            row[name+"_grid_mean_range_m"] = float(grid_range.mean())
        diffs = []
        for f, v, ok, (left, right) in zip(cfg["fits"], items, valid, common, strict=True):
            row[f"median_m_{f}"] = v["rows"]["median"]["depth_m"]
            row[f"delta_m_{f}"] = (common_loss(v, "median")-common_loss(v, "mean") if ok else None)
            row[f"inter_delta_m_{f}"] = right-left if comparable else None
            if comparable:
                diffs.append(right-left)
        row["inter_flip"] = int(min(diffs) < 0 < max(diffs)) if comparable else None
        result.append(row)
    return result


def selection(primary, stability):
    cases = list(primary.values())
    ok = [v for v in cases if v["rows"]["mean"]["measured"]]
    missed = [v for v in cases if not v["rows"]["mean"]["measured"]]
    by_seed = groups(primary, ("texture",))
    activity = {s: [k.diameter_m for k, v in group.items() if v["rows"]["mean"]["measured"]]
                for (s,), group in by_seed.items()}
    cluster_d = {s: paired(sub)["delta_m"] for (s,), sub in by_seed.items()}
    delta_sum = sum(common_loss(v, "median") - common_loss(v, "mean") for v in ok)
    shifts = [v["rows"]["mean"]["truth_m"] - v["full_ref"] for v in ok]
    weights = defaultdict(float)
    contribution = defaultdict(float)
    for key, v in primary.items():
        row = v["rows"]["mean"]
        if row["measured"]:
            w = 1 / (len(activity) * len(activity[key.texture]))
            weights[key.diameter_m] += w
            contribution[row["strict_status"]] += w * (common_loss(v, "median")-common_loss(v, "mean"))
    ret = dict(
        available_diameters=activity, texture_delta_m=cluster_d,
        primary_weights_by_size=dict(weights), contributions_m=dict(contribution),
        strict_counts=dict(Counter(v["rows"]["mean"]["strict_status"] for v in cases)),
        lost_grid=sum(int((~v["mask"]).sum()) for v in cases),
        lost_floor=sum(v["floor"]-v["rows"]["mean"]["n_floor"] for v in cases),
        lost_rim=sum(v["rim"]-v["rows"]["mean"]["n_rim"] for v in cases),
        floor_total=sum(v["floor"] for v in cases), rim_total=sum(v["rim"] for v in cases),
        grid_total=sum(v["mask"].size for v in cases),
        max_abs_truth_shift_m=max(map(abs, shifts)),
        mean_abs_truth_shift_m=fmean(map(abs, shifts)),
        mean_missing_delta_to_tie_m=-delta_sum/len(missed),
        equal_penalty_delta_m=delta_sum/len(cases),
        equal_size_delta_m=fmean(paired(sub)["delta_m"] for sub in
                                 groups(primary, ("diameter_m",)).values()),
        all_full_baselines=all(v["rows"][m]["coverage"] == 1. for v in cases
                               for m in ("zero", "sweep")),
        median_ae_on_retained_m=fmean(common_loss(v, "median") for v in ok),
        sweep_own_ae_retained_m=fmean(own_loss(v, "sweep") for v in ok),
        sweep_own_ae_missed_m=fmean(own_loss(v, "sweep") for v in missed),
        missing_delta_bounds_m=[
            dict(max_abs_m=b, low_m=(delta_sum-b*len(missed))/len(cases),
                 high_m=(delta_sum+b*len(missed))/len(cases))
            for b in (0.001, 0.005, 0.010)],
    )
    ret["repeat_summary"] = {}
    for kind in "PMF":
        subset = [r for r in stability if r["kind"] == kind]
        kept = [r for r in subset if r["n_measured"] == 3]
        matched = [r for r in subset if r["inter_measured"]]
        ret["repeat_summary"][kind] = dict(
            patterns=dict(Counter(r["status_11_41_73"] for r in subset)),
            all_init=len(kept), common_support=len(matched),
            flipped=sum(r["inter_flip"] for r in matched),
            median_depth_range_m=median(r["median_range_m"] for r in kept),
            max_depth_range_m=max(r["median_range_m"] for r in kept),
            median_grid_mean_range_m=median(r["median_grid_mean_range_m"] for r in subset),
            inter_delta_by_init_m=[avg(r[f"inter_delta_m_{f}"] for r in matched) for f in (11, 41, 73)],
        )
    return ret


def costs(primary, cfg):
    """Scenario costs on all planned units, not imputed measurements."""
    out = []
    for strict in (False, True):
        for factor in (0.5, 1., 2.):
            skipped, scores = {}, {}
            for name in ("mean", "median", "sweep", "zero"):
                total = 0.
                skipped[name] = 0
                for v in primary.values():
                    domain = np.isfinite(v["maps"][name])
                    ready, status, _, _ = gate(v["zones"], domain, cfg["require_region_fraction"])
                    charge_observed = (status == "ok") if strict else ready
                    if charge_observed:
                        total += own_loss(v, name)
                    else:
                        total += factor * abs(v["full_ref"])
                        skipped[name] += 1
                scores[name] = total / len(primary)
            out.append(dict(rule="strict" if strict else "frozen", multiplier=factor,
                            n=len(primary), missing_gs=skipped["median"],
                            missing_sweep=skipped["sweep"], missing_zero=skipped["zero"],
                            **{m+"_cost_m": c for m, c in scores.items()},
                            delta_m=scores["median"]-scores["mean"]))
    return out


def csv_text(rows):
    fields = list(dict.fromkeys(field for r in rows for field in r))
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(x, ".12g") if isinstance(x, float) else x for k, x in row.items()})
    return stream.getvalue()


def run(root):
    cfg, data, checks, summary = reconstruct(root)
    first = {k: v for k, v in data.items() if k.init == cfg["fits"][0]}
    primary = {k: v for k, v in first.items() if k.kind == "P" and k.views == "wide"}
    repeated = init_analysis(cfg, data)
    reconcile(first, primary, summary, repeated, len(data))
    checks["reconciled"] = dict(by_kind=len(summary["by_kind"]), by_size=len(summary["by_size"]),
                                 bootstrap=2+len(summary["secondary"]),
                                 init_ranges=len(summary["median_init_range_m"]))
    checks["first_fit_unmeasurable"] = len(first) - sum(v["rows"]["mean"]["measured"]
                                                  for v in first.values())
    checks["selection"] = selection(primary, repeated)
    tables = [group_row(group, view, kind, "all")
              for (kind, view), group in groups(first, ("kind", "views")).items()]
    wide = {k: v for k, v in first.items() if k.views == "wide"}
    tables.extend(group_row(group, "wide", kind, d) for (kind, d), group in
                  groups(wide, ("kind", "diameter_m")).items())
    return {
        "checks.json": json.dumps(checks, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
        "wide_pairs.csv": csv_text(wide_rows(primary)),
        "contrasts.csv": csv_text(contrasts(first, primary, cfg)),
        "groups.csv": csv_text(tables),
        "stability.csv": csv_text(repeated),
        "failure_cost.csv": csv_text(costs(primary, cfg)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Read-only lunar-gs primary root")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--save", action="store_true", help="Write only audit tables beside script")
    flags.add_argument("--check", action="store_true", help="Require exact saved tables")
    args = parser.parse_args()
    report = run(args.root.resolve())
    folder = Path(__file__).resolve().parent
    for name, value in report.items():
        if args.save:
            (folder/name).write_text(value, encoding="utf8", newline="\n")
        if args.check:
            require((folder/name).read_text(encoding="utf8") == value, f"snapshot differs: {name}")
    print("E001 cache, trials and summary cross-checks passed.")
    print(report["contrasts.csv"].splitlines()[0])
    for line in report["contrasts.csv"].splitlines()[1:3]:
        print(line)


if __name__ == "__main__":
    main()
