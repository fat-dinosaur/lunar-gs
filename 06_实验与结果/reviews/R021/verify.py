"""Stage 2. CPU-only read-only E006 archive review. No solver or original scorer imports."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
from statistics import median, fmean, stdev, correlation
import subprocess

from phase1 import (audit, inference, HERE, CLI_REPORT, CSV_SHA, check, digest, encode, independent)
from optics import Field, INDEX, SEAL_SHA, byte_id
import numpy as np

REPORT = "eba024cc5ea52292a6ccff64cc0b0b71a6cbf7fc100540b4bac2a7be0873427d"
REVISION = "06256800cb3c6ef650d789bec3d24eeafa299181"
FILES = {"trials.csv": CSV_SHA, "sealed.json": SEAL_SHA,
         "manifest.json": "84ffb024a7923dc1b2c43d402e3b8d85d3758ad7c059560329a9e6642a97cf2b",
         "summary.json": "84764fc9175e756a41e9f9f135878ea611783340f3fd3cdc6ac374d2173c9993"}
CONFIG = "06_实验与结果/protocols/E006.json"
LOCK = "05_算法代码/curvature/lock.json"
SRC = "05_算法代码/src/lunargs/"
NAMES = ("terrain", "matching", "challenge", "pyramid", "pyramid_batch", "curvature", "cohort")
INPUTS = [SRC+s+".py" for s in NAMES]+[LOCK, SRC+"score_cohort.py", CONFIG]
METHODS = audit.METHODS
GAUSS = METHODS[2:]
CELLS = audit.CELLS
LIMITS = {name: float(t) for name, t in inference.LIMITS.items()}
ROI = np.s_[8:56, 8:56]


def git_source(revision, path):
    return subprocess.check_output(["git", "show", revision+":"+path], cwd=HERE)


def canonical(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n").encode()


def compare_stage(records, saved):
    if saved:
        check(digest(CLI_REPORT.read_bytes()) == REPORT, "wrong independent report")
        report = audit.read_strict(CLI_REPORT)
    else:
        report = independent(records/"trials.csv")
    check(digest(encode(report)) == REPORT, "independent report digest mismatch")
    check(not report["needs_precision"] and report["csv_sha256"] == CSV_SHA, "R013 precision flag")
    summary = audit.read_strict(records/"summary.json")
    differences = audit.compare(report["summary"], summary)
    check(not differences, differences[:5])
    return report, summary


def check_chain(records, raw):
    for name, expected in FILES.items():
        check(digest((records/name).read_bytes()) == expected, "bad record: "+name)
    manifest = audit.read_strict(records/"manifest.json")
    registry = audit.read_strict(records/"sealed.json")
    check(digest((raw/"sealed.json").read_bytes()) == SEAL_SHA, "training seal differs")
    check(manifest["id"] == "E006" and manifest["kind"] == "simulation"
          and manifest["revision"] == REVISION and manifest["rows"] == 8192
          and manifest["dirty_inputs"] is False, "record identity")
    check(manifest["outputs"] == {n: FILES[n] for n in ("trials.csv", "summary.json")}, "exports")
    sources = {k: git_source(audit.REV, k) for k in INPUTS}
    for k in INPUTS+[SRC+"records.py", "06_实验与结果/protocols/E006_实施.md"]:
        check(git_source(audit.REV, k) == git_source(REVISION, k), "frozen source drift: "+k)
    check({k: digest(v) for k, v in sources.items()} == manifest["inputs"], "source digest")
    cfg, lock = json.loads(sources[CONFIG]), json.loads(sources[LOCK])
    for k, v in cfg["variants"].items():
        check(v == lock["methods"][k], "variant drift")
    for k, v in sources.items():
        if Path(k).name in lock["files"]:
            check(digest(v) == lock["files"][Path(k).name], "prior variant source drift")
    context = registry["context"]
    run = manifest["run"]
    check(context["config"] == digest(canonical(cfg)) and context["split"] == run["split"]
          == "evaluation", "wrong role/configuration")
    check(context["code"] == {k: digest(sources[k]) for k in INPUTS[:-2]}, "prediction source")
    check(digest(canonical(context)) == registry["signature"] == run["signature"]
          and run["registry"] == SEAL_SHA, "wrong signature")
    check(all(run[k] == v for k, v in context["runtime"].items()), "runtime mismatch")
    seeds = [int(s.split("-")[1]) for s in cfg["roles"]["evaluation"]]
    keys = [f"s{s}_a{a}" for s in seeds for a in (4, 16)]
    check(sorted(seeds) == list(audit.roster("evaluation")) and len(set(keys)) == 256, "roster")
    check(set(keys) == set(registry["bundles"]) == {p.stem for p in (raw/"bundles").glob("*.npz")},
          "missing or extra NPZ")
    return seeds, registry, run["fit_seconds"]


def read_bundle(path, info, sig, stats):
    base = {"alpha0", "init_m", "init_mean_m", "fitted", "weight", "information"}
    expected = base | set(METHODS) | {p+m for m in GAUSS for p in ("centers_", "opacity_")}
    check(set(info["hashes"]) == expected and info["key"] == path.stem and
          info["signature"] == sig, "wrong array registry")
    with np.load(path, allow_pickle=False) as f:
        check(set(f.files) == expected | {"meta", "images", "times"}
              and len(set(f.files)) == len(f.files), "missing or duplicate member")
        check(str(f["meta"]).encode() == canonical(info), "embedded registry")
        times = json.loads(str(f["times"]))
        check(set(times) == set(METHODS)-{"init_mean"} and all(math.isfinite(v) and v >= 0
                                                             for v in times.values()), "timing")
        arrays = {}
        for name in sorted(expected | {"images"}):
            x = f[name]
            shape = (12, 2, 64, 64) if name in ("images", "fitted") else (12, 64, 64)
            check(x.shape == shape and x.dtype.str == ("<f8" if name == "robust" else "<f4"),
                  "shape/dtype mismatch: "+name)
            want = info["images"] if name == "images" else info["hashes"][name]
            check(byte_id(x) == want, f"bad digest {path.stem} {name}")
            stats["array_count"] += 1
            stats["array_bytes"] += x.nbytes
            if name not in METHODS:
                check(np.isfinite(x).all(), f"nonfinite auxiliary {name}")
            if name.startswith("opacity_") or name == "alpha0":
                check(x.min() >= 0 and x.max() <= 1, "nonphysical opacity")
                stats["opacity_min"] = min(stats["opacity_min"], float(x.min()))
                stats["opacity_max"] = max(stats["opacity_max"], float(x.max()))
                stats["opacity_below_half"] += int(np.count_nonzero(x < .5))
            if name.startswith("centers_"):
                check(np.max(np.abs(x)) <= 3., "center outside allowed range")
            arrays[name] = x
    for m in (*GAUSS, "init_mean"):
        alpha = arrays["alpha0" if m == "init_mean" else "opacity_"+m]
        check(np.array_equal(np.isfinite(arrays[m]), alpha >= .5), "opacity support differs")
    check(np.array_equal(arrays["init_mean"], np.where(arrays["alpha0"] >= .5, arrays["init_mean_m"],
                                                       np.nan), equal_nan=True), "init mismatch")
    img = arrays["images"]
    check(img.min() >= 0 and img.max() <= 1, "input outside detector range")
    for d in (8, 12):
        for w in "PMF":
            f, c = (img[INDEX[d, label, w]] for label in ("fixed", "changed"))
            check(np.array_equal(f[0], c[0]) and not np.array_equal(f[1], c[1]), "light slot mixup")
            stats["identical_first_views"] += 1
    return {k: arrays[k] for k in METHODS}, times


def contrast(z, masks):
    # Sort Python binary64 values explicitly, including float32 predictions.
    rim, floor = (median(z[mask].astype(float).tolist()) for mask in masks)
    return rim-floor


def measure(z, truth, masks):
    target = z[ROI]
    ok = np.isfinite(target) & (np.abs(target) <= 3)
    n = int(ok.sum())
    gap = 3.-np.abs(target.astype(float))
    edge = int(np.count_nonzero(ok & (gap <= .05000001)))
    strict = int(np.count_nonzero(ok & (gap <= .05)))
    e = mae = None
    if n == 2304:
        e = contrast(z, masks)-contrast(truth, masks)
        mae = float(np.abs(target.astype(float)-truth[ROI]).mean())
    return n, edge, e, mae, strict


def distance(errors):
    p, m, f = errors
    parts = (abs(p), abs(m), abs(f), abs(p-m), abs(p-f), abs(m-f))
    risk = max(0., p, m, f)-min(0., p, m, f)
    check(risk == max(parts), "diameter invariant")
    return risk, parts


def parse_cell(estimates, seed, angle, diameter, light, m, field, stats):
    truth, masks = field
    label = f"s{seed}_a{angle}_{diameter}_{light[0]}_{m}"
    refs = [contrast(truth[w], masks) for w in "PM"]
    row = [label, seed, angle, diameter, light, m, *refs]
    bad, errors = "", []
    for w in "PMF":
        z = estimates[m][INDEX[diameter, light, w]]
        n, edge, e, mae, strict = measure(z, truth[w], masks)
        row.extend((n, edge, e, mae))
        stats["edge_extension_count"] += edge-strict
        stats["exact_boundary"][m] += int(np.count_nonzero(np.abs(z[ROI]) == 3))
        stats["out_by_one_ulp"][m] += int(np.count_nonzero(
            np.abs(z[ROI]) == np.nextafter(np.float32(3.), np.float32(4.))))
        stats["endpoints"][m] += edge
        stats["world_predictions"] += 1
        if e is None:
            bad += w
            v = z[ROI]
            invalid = ~np.isfinite(v) | (np.abs(v) > 3)
            stats["invalid_pixels"][m] += int(invalid.sum())
            stats["nonfinite_pixels"][m] += int((~np.isfinite(v)).sum())
            stats["below_minus3"][m] += int((v < -3).sum())
            stats["above_plus3"][m] += int((v > 3).sum())
            if m == "curvature":
                stats["failures"].append(dict(case=label, world=w, n=n, edge=edge,
                                              bad_m=[float(x) for x in v[invalid]],
                                              in_ring_or_floor=int(np.count_nonzero(
                                                  invalid & (masks[0] | masks[1])[ROI]))))
        else:
            errors.append(e)
    risk, parts = (None, None) if bad else distance(errors)
    stats["states"][m][bad or "ok"] += 1
    row.extend((bad or "ok", risk))
    return row, (risk, parts)


def check_trials(records, raw, seeds, registry, timers):
    stats = dict(array_count=0, array_bytes=0, opacity_min=1., opacity_max=0., opacity_below_half=0,
                 identical_first_views=0, edge_extension_count=0, world_predictions=0, failures=[],
                 states={m: Counter() for m in METHODS}, row_count=0, text_diffs=Counter(),
                 max_text_delta_m=0.)
    for k in ("exact_boundary", "out_by_one_ulp", "endpoints", "invalid_pixels", "nonfinite_pixels", "below_minus3", "above_plus3"):
        stats[k] = dict.fromkeys(METHODS, 0)
    totals = Counter()
    table, measurements, boundary = {}, {}, {}
    regenerated = io.StringIO()
    output = csv.writer(regenerated, lineterminator="\n")
    output.writerow(audit.HEADER)
    with (records/"trials.csv").open(encoding="utf8", newline="") as f:
        exported = csv.reader(f, strict=True)
        check(tuple(next(exported)) == audit.HEADER, "CSV header")
        for seed in seeds:
            field = Field(seed)
            targets = {d: field.truth(d) for d in (8, 12)}
            for angle in (4, 16):
                key = f"s{seed}_a{angle}"
                path = raw/"bundles"/(key+".npz")
                arrays, times = read_bundle(path, registry["bundles"][key], registry["signature"], stats)
                totals.update(times)
                for d, light, method in product_cells():
                    row, values = parse_cell(arrays, seed, angle, d, light, method, targets[d], stats)
                    slot = seed, (angle, d, light), method
                    table[slot], measurements[slot] = values, dict(zip(audit.HEADER, row, strict=True))
                    if method == "curvature" and values[0] is None:
                        # Diagnostic only. One representable outward step is hypothetically
                        # set to the actual boundary in a copy. No solver or disk changes.
                        maps = arrays[method].copy()
                        hit = np.abs(maps) == np.nextafter(np.float32(3.), np.float32(4.))
                        maps[hit] = np.copysign(3., maps[hit])
                        trial_errors = []
                        for w in "PMF":
                            pred = maps[INDEX[d, light, w]]
                            ref, regions = targets[d]
                            trial_errors.append(measure(pred, ref[w], regions)[2])
                        check(None not in trial_errors, "one-step sensitivity undefined")
                        boundary[slot] = distance(trial_errors)
                    stored = next(exported)
                    rebuilt = ["" if x is None else format(x, ".12g") if type(x) is float else str(x)
                               for x in row]
                    output.writerow(rebuilt)
                    for k, x, y, val in zip(audit.HEADER, rebuilt, stored, row, strict=True):
                        if type(val) is float:
                            stats["max_text_delta_m"] = max(stats["max_text_delta_m"], abs(val-float(y)))
                        if x != y:
                            stats["text_diffs"][k] += 1
                            check(type(val) is float and abs(val-float(y)) <= 5.e-11,
                                  f"mismatch {row[0]} {k} {x!r} vs {y!r}")
                    stats["row_count"] += 1
        check(next(exported, None) is None and len(table) == 8192, "row roster")
    check(dict(totals) == timers, "fit timing totals")
    stats["recomputed_csv"] = digest(regenerated.getvalue().encode())
    stats["csv_byte_equal"] = stats["recomputed_csv"] == CSV_SHA
    stats["min_1m_gap_m"] = min(abs(value-1.) for value, _ in table.values() if value is not None)
    check(stats["csv_byte_equal"], "raw values failed CSV regeneration")
    return table, stats, measurements, boundary


def product_cells():
    for d in (8, 12):
        for light in ("fixed", "changed"):
            for method in METHODS:
                yield d, light, method


def label(cell):
    return "a%d_d%d_%s" % cell


def quantiles(xs):
    values = sorted(xs)
    n = len(values)
    if n == 0:
        return dict(n=0, mean=None, median=None, p90=None, maximum=None)
    i, t = divmod(9*(n-1), 10)
    p90 = values[i]+t/10*(values[min(n-1, i+1)]-values[i])
    return dict(n=n, mean=fmean(values), median=median(values), p90=p90, maximum=values[-1])


def resample(values):
    x = np.asarray(values)
    rng = np.random.default_rng(601208)
    draws = rng.choice(x, size=(20000, len(x)), replace=True)
    lower, upper = np.percentile(draws.mean(axis=1), (2.5, 97.5))
    return dict(n=len(values), mean=fmean(values), low=float(lower), high=float(upper))


def comparison(table, seed, baseline):
    pairs = [(table[seed, c, baseline], table[seed, c, "curvature"]) for c in CELLS]
    cap = lambda x: 2. if x is None else min(x, 2.)
    capped = fmean(cap(b[0])-cap(a[0]) for a, b in pairs)
    if any(a[0] is None or b[0] is None for a, b in pairs):
        return dict(complete=False, win=False, capped=capped)
    delta = [b[0]-a[0] for a, b in pairs]
    components = [fmean(b[1][j]-a[1][j] for a, b in pairs) for j in range(6)]
    margins = [-LIMITS[baseline]-fmean(delta), *(.025-c for c in components), .25-max(delta)]
    return dict(complete=True, win=min(margins) >= 0, capped=capped, delta=fmean(delta),
                parts=components, margins=margins, diffs=delta, gain=margins[0] >= 0,
                protected=min(margins[1:-1]) >= 0, cell=margins[-1] >= 0)


def right_tail(k):
    return sum(math.comb(128, i) for i in range(k, 129))


def family_check(table, seeds, report, summary):
    """Full-precision per-terrain ledger, exact ordering even if p rounds to 1."""
    stats, work = {}, {}
    for method in LIMITS:
        results = {s: comparison(table, s, method) for s in sorted(seeds)}
        work[method] = results
        for s, r in results.items():
            rounded = report["blocks"][method][str(s)]
            for field in ("complete", "win", "gain", "protected", "cell"):
                check(r.get(field) == rounded.get(field), "changed block gate")
            if r["complete"]:
                for name, value in zip(("gain", *inference.TERMS, "cell"), r["margins"], strict=True):
                    old = rounded["margin_m"][name]
                    check((value >= 0) == (old >= 0) and abs(value-old) <= rounded["precision_m"],
                          "numeric margin changed")
        ok = [v for v in results.values() if v["complete"]]
        wins = sum(v["win"] for v in ok)
        stats[method] = dict(planned=128, complete=len(ok), wins=wins,
                             incomplete=[s for s, x in results.items() if not x["complete"]],
                             pass_gain=sum(q["gain"] for q in ok),
                             pass_components=sum(q["protected"] for q in ok),
                             pass_cell=sum(q["cell"] for q in ok),
                             p=right_tail(wins)/2**128,
                             R_change_m=resample([r["delta"] for r in ok]),
                             capped_change_m=resample([r["capped"] for r in results.values()]),
                             components={k: quantiles(r["parts"][j] for r in ok)
                                         for j, k in enumerate(inference.TERMS)})
    order = sorted(stats, key=lambda b: (right_tail(stats[b]["wins"]), b))
    adj = 0
    for mult, method in zip((4, 3, 2, 1), order, strict=True):
        row = stats[method]
        adj = max(adj, min(2**128, mult*right_tail(row["wins"])))
        row.update(adjusted_p=adj/2**128, passed=20*adj <= 2**128)
    discrepancies = audit.compare(stats, summary["comparisons"])
    check(not discrepancies and all(r["passed"] for r in stats.values()) == summary["passed_all"],
          discrepancies[:3])
    return work, order, stats


def raw_rollup(table, measurements, slots):
    complete = [slot for slot in slots if table[slot][0] is not None]
    risks = [table[k][0] for k in complete]
    result = dict(planned=len(slots), complete=len(complete), R=quantiles(risks),
                  over_1m=sum(x > 1 for x in risks),
                  capped_R=quantiles([min(x, 2.) for x in risks]+[2.]*(len(slots)-len(complete))))
    for w in "PMF":
        for key, col in (("signed", "e"), ("grid", "mae")):
            values = [measurements[k][col+"_"+w] for k in slots]
            result[key+"_"+w] = quantiles([x for x in values if x is not None])
        for key, col in (("finite", "n"), ("endpoint", "edge")):
            result[key+"_"+w] = sum(measurements[k][col+"_"+w] for k in slots)
    result["absolute"] = {t: quantiles([table[k][1][j] for k in complete])
                          for j, t in enumerate(inference.TERMS)}
    return result


def flatten(report, prefix=""):
    if isinstance(report, dict):
        for k, v in report.items():
            yield from flatten(v, prefix+"/"+k)
    elif isinstance(report, list):
        for i, v in enumerate(report):
            yield from flatten(v, prefix+"/"+str(i))
    else:
        yield prefix, report


def match_stats(expected, author):
    delta = audit.compare(expected, author)
    check(not delta, delta[:5])
    left, right = dict(flatten(expected)), dict(flatten(author))
    diffs = [(abs(x-right[k]), k) for k, x in left.items() if isinstance(x, float)]
    return dict(leaves=len(left), floats=len(diffs), max_abs_diff=max(diffs)[0],
                max_diff_path=max(diffs)[1])


def full_summary(table, measurements, seeds, family):
    def rollup(cells, method):
        return raw_rollup(table, measurements, [(s, c, method) for s in seeds for c in cells])
    return dict(split="evaluation", n_blocks=len(seeds), n_inputs=24*len(seeds), n_rows=len(table),
                methods={m: rollup(CELLS, m) for m in METHODS},
                strata={label(c): {m: rollup([c], m) for m in METHODS} for c in CELLS},
                comparisons=family, passed_all=all(r["passed"] for r in family.values()))


def strata_rows(full, table, seeds):
    for c in CELLS:
        item = full["strata"][label(c)]
        for rank, m in enumerate(sorted(METHODS, key=lambda k: (item[k]["R"]["mean"], k)), 1):
            row = item[m]
            paired = [table[s, c, "curvature"][0]-table[s, c, m][0] for s in seeds
                      if table[s, c, "curvature"][0] is not None and table[s, c, m][0] is not None]
            yield dict(condition=label(c), method=m, rank_by_available_mean=rank,
                       n=row["complete"], failed=128-row["complete"], over_1m=row["over_1m"],
                       mean_m=row["R"]["mean"], median_m=row["R"]["median"],
                       p90_m=row["R"]["p90"], maximum_m=row["R"]["maximum"],
                       capped_mean_m=row["capped_R"]["mean"], paired_n=len(paired),
                       paired_candidate_minus_method_m=fmean(paired),
                       worsened_over_025=sum(x > .25 for x in paired),
                       **{t+"_mean_m": row["absolute"][t]["mean"] for t in inference.TERMS})


def dependence(matrix):
    # Correlate across seeds with the condition held fixed on each axis.
    cols = list(zip(*matrix))
    corrs = [correlation(x, y) for j, x in enumerate(cols) for y in cols[j+1:]]
    light = [correlation(cols[j], cols[j+1]) for j in (0, 2, 4, 6)]
    actual = stdev([fmean(x) for x in matrix])/math.sqrt(len(matrix))
    diagonal = math.sqrt(math.fsum(stdev(col)**2 for col in cols)/len(matrix))/8
    return dict(min_r=min(corrs), max_r=max(corrs), avg_r=fmean(corrs),
                light_r=light, cluster_se_m=actual, diagonal_se_m=diagonal,
                se_ratio=actual/diagonal)


def supplemental(table, seeds, work, summary, boundary):
    altered = table | boundary
    diagnostic, details = [], {}
    for m, ledger in work.items():
        ok = {s: v for s, v in ledger.items() if v["complete"]}
        diffs = [v["diffs"] for v in ok.values()]
        dep = dependence(diffs)
        margins = [(abs(x), x, s, name) for s, r in ok.items()
                   for name, x in zip(("gain", *inference.TERMS, "cell"), r["margins"], strict=True)]
        _, nearest, key, which = min(margins)
        gates = Counter("".join(t for t, gate in zip("GPC", ("gain", "protected", "cell"))
                                if not r[gate]) or "win" for r in ok.values())
        failed = {k: sum(v["parts"][j] > .025 for v in ok.values())
                  for j, k in enumerate(inference.TERMS)}
        affected = {str(s): comparison(altered, s, m) for s in ledger if not ledger[s]["complete"]}
        added = sum(v["win"] for v in affected.values())
        increases = [(v["diffs"][i], s, label(c)) for s, v in ok.items() for i, c in enumerate(CELLS)]
        block_extremes = [(r["delta"], s) for s, r in ok.items()]
        details[m] = dict(closest=dict(seed=key, gate=which, margin_m=nearest),
                          missed_gates=gates, failed_components=failed,
                          dependence_of_changes=dep, worst_cell=max(increases),
                          best_cell=min(increases), worst_block=max(block_extremes),
                          best_block=min(block_extremes),
                          extra_winning_seeds_if_boundary=[int(s) for s, v in affected.items() if v["win"]],
                          if_boundary_win_total=gates["win"]+added)
        comparison_row = summary["comparisons"][m]
        signs = [r["delta"] for r in ok.values()]
        diagnostic.append(dict(method=m, n=len(ok), wins=gates["win"],
                               lower_mean_blocks=sum(x < 0 for x in signs),
                               pass_gain=comparison_row["pass_gain"],
                               pass_components=comparison_row["pass_components"],
                               pass_cell=comparison_row["pass_cell"],
                               G_only=gates["G"], P_only=gates["P"], C_only=gates["C"],
                               GP=gates["GP"], GC=gates["GC"], PC=gates["PC"], GPC=gates["GPC"],
                               mean_change_m=fmean(signs), median_change_m=median(signs),
                               p90_change_m=quantiles(signs)["p90"], max_block_change_m=max(signs),
                               max_cell_change_m=max(increases)[0], blocks_over_025=gates["C"]+
                               gates["GC"]+gates["PC"]+gates["GPC"],
                               cells_over_025=sum(x > .25 for x, s, c in increases),
                               capped_change_m=comparison_row["capped_change_m"]["mean"],
                               sensitivity_wins=gates["win"]+added,
                               **{k+"_miss": v for k, v in failed.items()},
                               avg_condition_corr=dep["avg_r"], se_ratio=dep["se_ratio"]))
    extra = {}
    for m in METHODS:
        rows = [(value[0], s, label(c)) for (s, c, method), value in table.items()
                if m == method and value[0] is not None]
        tail = Counter(s for x, s, _ in rows if x > 1)
        groups = [[table[s, c, m][0] for c in CELLS] for s in sorted(seeds)]
        complete = [v for v in groups if None not in v]
        extra[m] = dict(n_complete_blocks=len(complete), worst=max(rows), tail_blocks=len(tail),
                        blocks_two_or_more=sum(n >= 2 for n in tail.values()),
                        max_tail_cells=max(tail.values(), default=0),
                        dependence_of_risk=dependence(complete))
    return diagnostic, details, extra


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue().encode()


def run(root, saved=False):
    records = root/"06_实验与结果"/"records"/"E006"
    raw = root/"local"/"04_训练输出"/"E006"
    report, summary = compare_stage(records, saved)
    seeds, registry, timers = check_chain(records, raw)
    table, counts, measurements, boundary = check_trials(records, raw, seeds, registry, timers)
    work, order, stats = family_check(table, seeds, report, summary)
    full = full_summary(table, measurements, seeds, stats)
    raw_stats = match_stats(full, summary)
    diagnostic, details, extra = supplemental(table, seeds, work, full, boundary)
    def ranking(field):
        return sorted(METHODS, key=lambda m: (full["methods"][m][field]["mean"], m))
    image_ids = [(k, v["images"]) for k, v in
                 sorted(registry["bundles"].items(), key=lambda item:
                        tuple(map(int, item[0][1:].split("_a"))))]
    image_report = audit.read_strict(HERE/"images.json")
    check(image_report["ordered_input_hashes_sha256"] == digest(encode(image_ids)),
          "archive differs from regenerated image digest")
    verification = dict(files=FILES, R013_sha256=REPORT, signature=registry["signature"],
                        archive=counts, R013_vs_summary=match_stats(report["summary"], summary),
                        raw_vs_summary=raw_stats, holm_order_exact=order,
                        methods_by_available_mean=ranking("R"), methods_by_capped_mean=ranking("capped_R"),
                        full_comparisons=stats, diagnostics=details, tails=extra,
                        boundary_diagnostic_R_m={f"s{s}_{label(c)}": r[0]
                                                 for (s, c, m), r in boundary.items()})
    return {"validation.json": encode(verification), "diagnostics.csv": csv_bytes(diagnostic),
            "strata.csv": csv_bytes(list(strata_rows(full, table, seeds)))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--saved", action="store_true", help="check phase1 --save before comparison")
    cli.add_argument("--write", action="store_true", help="update only the three R021 review outputs")
    options = cli.parse_args()
    for filename, data in run(options.root, options.saved).items():
        path = HERE/filename
        if options.write:
            path.write_bytes(data)
        else:
            check(data == path.read_bytes(), "report differs: "+filename)
        print(filename, digest(data), "written" if options.write else "verified")
