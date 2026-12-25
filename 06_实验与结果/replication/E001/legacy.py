"""将独立复算结果投影回 E001 旧表的定义与精度，逐行逐项核对。"""
from collections import defaultdict

from inputs import ARCHIVE, csv_bytes, index_unique, json_bytes, np, require, sha
from measure import METHOD


def rows_for(c, scores):
    group = "ABCSZ"
    dom = scores.domain(group)
    for code, name in METHOD.items():
        x = scores.metric(group, code)
        yield dict(**c._asdict(), method=name, truth_m=dom["truth_m"], depth_m=x["depth_m"],
                   depth_ae_m=x["depth_ae_m"], measured=int(x["depth_m"] is not None),
                   strict_status=dom["strict_status"], n_floor=dom["n_floor"], n_rim=dom["n_rim"],
                   coverage=scores.domain(code)["surface_coverage"], n_common=dom["n_surface"],
                   **{k: x[k] for k in ("bias_m", "mae_m", "rmse_m", "slope_mae_deg",
                                        "image_rmse", "edge_fraction")})


def average(values):
    numbers = [x for x in values if x is not None]
    return float(np.mean(numbers)) if numbers else None


def old_contrast(pairs, candidate, strict=False):
    """仅重建旧表的簇均值和分位数，用于核对已归档字段。"""
    groups = defaultdict(list)
    for (texture, _), methods in sorted(pairs.items()):
        a, b = methods["mean"], methods[candidate]
        if a["measured"] and b["measured"] and (not strict or a["strict_status"] == "ok"):
            groups[texture].append(b["depth_ae_m"] - a["depth_ae_m"])
    if not groups:
        return None
    means = np.array([np.mean(v) for v in groups.values()])
    lo = hi = None
    if means.size > 1:
        sampled = np.random.default_rng(606).choice(means, (10000, means.size)).mean(axis=1)
        lo, hi = map(float, np.quantile(sampled, [0.025, 0.975]))
    return dict(baseline="mean", candidate=candidate, n_pairs=sum(map(len, groups.values())),
                n_textures=len(groups), delta_m=float(means.mean()), low_m=lo, high_m=hi)


def grouped(first, by_size):
    buckets = defaultdict(list)
    keys = ("kind", "views", "method") + (("diameter_m",) if by_size else ())
    for row in first:
        buckets[tuple(row[k] for k in keys)].append(row)
    for key, rows in sorted(buckets.items()):
        values = {k: average(r[k] for r in rows)
                  for k in ("depth_m", "depth_ae_m", "coverage", "mae_m", "rmse_m", "bias_m",
                            "slope_mae_deg", "image_rmse", "edge_fraction")}
        yield dict(zip(keys, key), n=len(rows), measured=sum(r["measured"] for r in rows),
                   strict=sum(r["strict_status"] == "ok" for r in rows), **values)


def reconstruct(cfg, rows):
    fields = ("texture", "views", "diameter_m", "kind", "init", "method")
    ledger = index_unique(rows, lambda r: tuple(r[k] for k in fields))
    fits = {key[:-1] for key in ledger}
    require(len(ledger) == len(fits)*len(METHOD) and
            all(k[-1] in METHOD.values() for k in ledger), "旧口径方法不全")
    first = [r for r in rows if r["init"] == cfg["fits"][0]]
    pairs, repeated, spreads = defaultdict(dict), defaultdict(list), defaultdict(list)
    for r in first:
        if r["kind"] == cfg["primary"]["kind"] and r["views"] == cfg["primary"]["views"]:
            pairs[r["texture"], r["diameter_m"]][r["method"]] = r
    for r in rows:
        if (r["views"] in cfg["repeats_for"] and r["diameter_m"] == cfg["repeat_diameter_m"]
                and r["method"] in ("mean", "median", "mode") and r["measured"]):
            repeated[r["kind"], r["method"], r["texture"]].append(r["depth_m"])
    for (kind, name, _), v in repeated.items():
        if len(v) == len(cfg["fits"]):
            spreads[kind+"_"+name].append(max(v) - min(v))
    return dict(n_fits=len(fits), n_rows=len(rows), primary=old_contrast(pairs, "median"),
                primary_strict=old_contrast(pairs, "median", True),
                secondary={m: old_contrast(pairs, m) for m in ("mode", "sweep", "zero")},
                median_init_range_m={k: float(np.median(v)) for k, v in spreads.items()},
                by_kind=list(grouped(first, False)), by_size=list(grouped(first, True)))


def verify_old(cfg, rows):
    summary = reconstruct(cfg, rows)
    out = {"trials.csv": csv_bytes(rows), "summary.json": json_bytes(summary)}
    for name, got in out.items():
        old = (ARCHIVE / name).read_bytes()
        if old != got:
            for i, (a, b) in enumerate(zip(old.splitlines(), got.splitlines()), 1):
                require(a == b, f"{name} 第 {i} 行不一致 {a!r} / {b!r}")
            raise ValueError(f"{name} 长度或换行不符")
    return dict(n_fits=summary["n_fits"], n_rows=summary["n_rows"],
                byte_identical={k: sha(v) for k, v in out.items()})
