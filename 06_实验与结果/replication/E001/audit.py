"""从只读缓存重建 E001 R1。只在本树 local/E001-R1 生成复算副本。"""
import argparse
from collections import Counter
import math
from pathlib import Path
import platform

from inputs import (HERE, LOCAL, MANIFEST_SHA, STREAM, csv_bytes, index_unique, json_bytes,
                    load_design, np, pinned_rows, plan, read_fit, require, save, scenes, sha)
from legacy import average, rows_for, verify_old
from measure import GROUPS, METHOD, assess, diagnose, predictions


def inventory(jobs, paths):
    arrived = index_unique(paths, lambda p: p.stem)
    extra = arrived.keys() - jobs.keys()
    require(not extra, f"计划外缓存 {sorted(extra)}")
    return [(c, arrived.get(tag)) for tag, c in jobs.items()]


def primary_rows(cfg, cases, results, states):
    rows = []
    for c in cases:
        if (c.kind, c.views, c.init) != (cfg["primary"]["kind"], cfg["primary"]["views"],
                                        cfg["fits"][0]):
            continue
        s = results.get(c.tag)
        d = s.domain("AB") if s else {}
        a = s.metric("AB", "A")["depth_ae_m"] if s else None
        b = s.metric("AB", "B")["depth_ae_m"] if s else None
        rows.append(dict(case=c.tag, **c._asdict(), fit_status=states[c.tag],
                         depth_status=d.get("depth_status", states[c.tag]),
                         strict_status=d.get("strict_status", states[c.tag]),
                         **{k: d.get(k) for k in ("n_surface", "surface_total", "n_slope", "slope_total",
                                                 "n_floor", "floor_total", "n_rim", "rim_total",
                                                 "truth_full_m", "truth_m")},
                         mean_ae_m=a, median_ae_m=b,
                         delta_m=None if a is None or b is None else b-a))
    index_unique(rows, lambda r: (r["texture"], r["diameter_m"]))
    for r in rows:
        r["planned_weight"] = 1 / len(rows)
    for strict, label in ((False, "actual_weight"), (True, "strict_weight")):
        counts = Counter(r["texture"] for r in rows if r["delta_m"] is not None
                         and (not strict or r["strict_status"] == "ok"))
        for r in rows:
            included = r["delta_m"] is not None and (not strict or r["strict_status"] == "ok")
            r[label] = 1/(len(counts)*counts[r["texture"]]) if included else 0.
    return rows


def effects(rows, weight):
    observed = [r for r in rows if r[weight]]
    by_t = Counter(r["texture"] for r in observed)
    planned = Counter(r["texture"] for r in rows)
    full = sorted(t for t in planned if by_t[t] == planned[t])
    effect = math.fsum(r["delta_m"]*r[weight] for r in observed) if observed else None
    return dict(
        planned=len(rows), measured=len(observed), textures=len(by_t),
        n_complete_textures=len(full), complete_textures=full, measured_only_delta_m=effect,
        full_design_delta_m=effect if len(rows) == len(observed) else None,
        full_design_status="ok" if len(rows) == len(observed) else "missing_pairs",
        by_diameter_m={str(d): dict(
            planned=sum(r["diameter_m"] == d for r in rows),
            measured=sum(r["diameter_m"] == d for r in observed),
            actual_weight=math.fsum(r[weight] for r in observed if r["diameter_m"] == d))
            for d in sorted({r["diameter_m"] for r in rows})})


def coverage(results, group):
    records = [s.domain(group) for s in results]
    report = dict(n_fits=len(records),
                  depth_failures=sum(r["depth_status"] != "ok" for r in records),
                  depth_status=dict(Counter(r["depth_status"] for r in records)),
                  strict_status=dict(Counter(r["strict_status"] for r in records)))
    for name in ("surface", "slope", "floor", "rim"):
        n = sum(r["n_"+name] for r in records)
        total = sum(r[name+"_total"] for r in records)
        report[name] = dict(valid=n, total=total, fraction=n/total if total else None)
    return report


def wide_control(cfg, cases, results):
    """首个种子的逐行描述，不在各自域间相减。平地的有符号深度就是伪起伏。"""
    output = {}
    for kind in cfg["kinds"]:
        subset = [results[c.tag] for c in cases if c.tag in results
                  and (c.kind, c.views, c.init) == (kind, "wide", cfg["fits"][0])]
        stats = {}
        for code, method in METHOD.items():
            for group in (code, "ABCSZ"):
                values = [r.metric(group, code) for r in subset]
                stats[method+"_"+group] = dict(
                    measured=sum(v["depth_m"] is not None for v in values),
                    mean_signed_depth_m=average(v["depth_m"] for v in values),
                    mean_absolute_depth_error_m=average(v["depth_ae_m"] for v in values))
        output[kind] = stats
    return output


def sweep_shift(primary, results):
    """可测主案例上，分别改变预测与真值的取样支撑，比较单坑深度变化。"""
    fits = [results[r["case"]] for r in primary if r["case"] in results]
    paired = [s for s in fits if all(s.domain(g)["depth_status"] == "ok" for g in ("S", "ABCSZ"))]
    shifts = [abs(s.metric("S", "S")["depth_m"] - s.metric("ABCSZ", "S")["depth_m"])
              for s in paired]
    truth = [abs(s.domain("S")["truth_m"] - s.domain("ABCSZ")["truth_m"]) for s in paired]
    return dict(n_paired=len(paired), max_abs_depth_shift_m=max(shifts, default=None),
                max_abs_truth_shift_m=max(truth, default=None))


def summary(cfg, jobs, states, results, primary):
    counts = Counter(states.values())
    require(states.keys() == jobs.keys() and
            set(results) == {tag for tag, state in states.items() if state == "ok"}, "实到状态不符")
    return dict(
        planned=len(jobs), arrived=len(jobs)-counts["missing_cache"],
        missing_files=counts["missing_cache"], fit_failures=counts["failed_fit"],
        verified_fits=len(results), fit_status=dict(counts),
        unavailable={k: v for k, v in states.items() if v != "ok"},
        primary=effects(primary, "actual_weight"), strict=effects(primary, "strict_weight"),
        primary_plan={r["case"]: {k: r[k] for k in
                      ("n_floor", "floor_total", "n_rim", "rim_total", "depth_status", "strict_status",
                       "delta_m", "actual_weight", "strict_weight")} for r in primary},
        primary_sweep_own_vs_five=sweep_shift(primary, results),
        primary_depth_status=dict(Counter(r["depth_status"] for r in primary)),
        support_by_group={g: coverage(results.values(), g) for g in GROUPS},
        wide_first_seed_row_means=wide_control(cfg, jobs.values(), results),
        ab_differs_from_five=sum(r.ids["AB"] != r.ids["ABCSZ"] for r in results.values()))


def save_diagnostic(stats, domains, scores, reason, folder=LOCAL):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "incomplete.json").write_bytes(json_bytes(
        dict(error=reason, summary=stats, supports=domains, scores=scores)))


def run(cache):
    import scipy

    cfg, run_info = load_design()
    jobs, pinned = plan(cfg), pinned_rows()
    require(cache.is_dir(), "找不到缓存目录")
    require(pinned is None or pinned.keys() == jobs.keys(), "R1 签名表与计划不符")
    states, results = {}, {}
    cases, domains, scores, old = [], [], [], []
    seconds = 0.
    peak = 0
    for c, path in inventory(jobs, cache.glob("*.npz")):
        if path is None:
            states[c.tag] = "missing_cache"
            continue
        p, images = scenes(cfg, c)
        data, stamp = read_fit(path, cfg, c, run_info, images, pinned)
        if not all(np.isfinite(data[k]).all() for k in ("opacity", "fitted")):
            states[c.tag] = "failed_fit"
            continue
        pred, rmse = predictions(cfg, c, data)
        s = assess(cfg, c, p.center, p.ground(c.kind), pred, rmse)
        states[c.tag] = "ok"
        results[c.tag] = s
        cases.append(dict(case=c.tag, **c._asdict(), stream=STREAM[c.views], fit_status="ok",
                          **stamp, **s.ids, **diagnose(cfg, c, p.center, data, pred)))
        domains.extend(s.supports.values())
        scores.extend(s.values.values())
        old.extend(rows_for(c, s))
        seconds += float(data["fit_seconds"])
        peak = max(peak, int(data["peak_vram_bytes"]))
    primary = primary_rows(cfg, jobs.values(), results, states)
    stats = summary(cfg, jobs, states, results, primary)
    index_unique(domains, lambda x: (x["case"], x["support"]))
    index_unique(scores, lambda x: (x["case"], x["support"], x["method"]))
    try:
        require(len(results) == len(jobs),
                f"未完整重放，实到 {stats['arrived']}，有效拟合 {len(results)}")
        require(round(seconds, 3) == run_info["sum_fit_seconds"] and peak == run_info["peak_vram_bytes"],
                "旧拟合计时或设备记录不符")
        stats["legacy"] = dict(manifest_sha256=MANIFEST_SHA, **run_info, **verify_old(cfg, old))
    except ValueError as exc:
        # 即使出现空域或旧表核对失败，也保留可解析的诊断，不覆盖正式结果。
        save_diagnostic(stats, domains, scores, str(exc))
        raise
    stats["source_sha256"] = {k: sha((HERE / k).read_bytes())
                              for k in ("audit.py", "inputs.py", "legacy.py", "measure.py", "field.py")}
    stats["versions"] = dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__)
    stats["method_codes"] = METHOD
    stats["streams"] = STREAM
    stats["diagnostics"] = {k: sum(r[k] for r in cases)
                            for k in ("low_w", "floor_low_w", "rim_low_w", "nonfinite_A",
                                      "nonfinite_B", "nonfinite_C", "invalid_sweep",
                                      "n_BC", "unequal_BC")}
    stats["tables"] = {}
    for name, records in (("cases", cases), ("supports", domains), ("scores", scores),
                          ("primary", primary)):
        payload = csv_bytes(records, 17)
        save(name + ".csv", payload)
        stats["tables"][name+".csv"] = dict(rows=len(records), sha256=sha(payload))
    save("summary.json", json_bytes(stats))
    print("旧档逐字节一致", stats["legacy"]["byte_identical"])
    print("实到", stats["arrived"], "主设计", stats["primary"])
    print("严格口径", stats["strict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    run(parser.parse_args().cache)
