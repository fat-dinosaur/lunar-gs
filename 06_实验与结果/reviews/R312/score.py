"""R312 post-lock scoring. E059 controls are recomputed and checked before reporting T."""
from pathlib import Path
import csv
import math
import sys
import numpy as np

from forecast import EXP, REC, HERE, TOPS, METHODS, VIEWS, need, verified, read, write, check, sha

MASKS = HERE.parent/"R278"
sys.path.insert(0, str(MASKS))
import terrain278

E59 = REC/"E059"
AREAS = ("lower", "upper", "full")
TAGS = ("30", "270", "U")
OLD = ("raw", "pc", "L", "R", "s", "w", "M", "F", "H")
ALL = OLD+METHODS
STEPS = ("x4", "x16", "y4", "y16")
PAIRS = (("BE", "BA"), ("BA", "BW"), ("BW", "B"), ("C", "B"), ("B", "T"),
         ("E", "A"), ("A", "W"), ("W", "C"))
COLS = slice(400, 1904)
TOL = 1.e-8


def crop(x):
    return np.stack([x[y+16:y+80, COLS] for y in TOPS])


def csv_write(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def provenance():
    man = read(E59/"manifest.json")
    fs = [E59/"predictions.json", REC/"E042/scores.json", VIEWS,
          MASKS/"reader1.json", MASKS/"reader2.json", MASKS/"terrain278.py"]
    for f in fs:
        need(sha(f) == man["inputs"][f.relative_to(EXP.parent).as_posix()], f.name)
    need(sha(E59/"trials.csv") == man["outputs"]["trials.csv"], "E059 control csv")
    fs += [E59/"trials.csv", E59/"manifest.json", HERE/"predictions.json", HERE/"score.py"]
    return {f.relative_to(EXP).as_posix(): sha(f) for f in fs}


def station_files(polar, run59, pred, s):
    history = read(E59/"predictions.json")["stations"][s]
    fb = history["fb"]
    partial = {k: [] for k in ("d0", "d1", "p0", "p1", *OLD[2:])}
    for t in TOPS:
        tag = f"{s}_{t}.npz"
        with verified(run59/tag, history["files"][tag]) as a:
            for k, bands in partial.items():
                bands.append(a[k][:, COLS].copy())
    old = {k: np.stack(v) for k, v in partial.items()}
    del partial
    with np.load(pred/(s+".npz"), allow_pickle=False) as seal:
        d0, d1 = (seal[key] for key in ("d0", "d1"))
        all_valid = np.isfinite(d0) | np.isfinite(d1)
        for name in METHODS:
            h = seal[name]
            need(np.array_equal(np.isfinite(h), all_valid) and (h[all_valid] > 0).all(), name)
            for u, v in ((d0, d1), (d1, d0)):
                one = np.isfinite(u) & ~np.isfinite(v)
                need(np.array_equal(h[one], u[one]), "preserve singleton")
        fresh = {k: seal[k][:, :, COLS].copy() for k in seal.files}
    init = (fresh["d0"], fresh["d1"])
    zs = []
    for i, light in enumerate(TAGS[:2]):
        key = s+"_"+light
        source = read(VIEWS)["views"][key]
        with verified(polar/"run/inputs"/(key+".npz"), source["input_sha256"]) as f:
            need(float(f["K"][0, 0])*float(f["baseline_m"]) == fb, "fb")
        with verified(polar/"run/predictions"/(key+".npz"), source["sgbm_sha256"]) as f:
            need(np.array_equal(crop(f["disparity_px"]), init[i], equal_nan=True), "source")
            need(np.array_equal(old["d"+str(i)], init[i], equal_nan=True), "E059 source")
            zs.append(crop(f["depth_m"]).astype(float))
    digest = read(REC/"E042/scores.json")[s]["reference_sha256"]
    with verified(polar/"eval"/(s+".npz"), digest) as f:
        q = crop(f["q"]).astype(bool)
        dt, zt = (crop(f[key]).astype(float) for key in ("disparity_px", "depth_m"))
    need(np.isfinite(dt[q]).all() and np.isfinite(zt[q]).all(), "reference")
    mask = terrain278.masks(s)
    area = {"full": q, "lower": q & crop(mask["lower"]), "upper": q & crop(mask["upper"])}
    need(not (area["lower"] & ~area["upper"]).any(), "nested")
    return fb, old, fresh, init, zs, dt, zt, area


def slices(step):
    axis = {"x": 2, "y": 1}[step[0]]
    a = [slice(None)]*3
    b = a.copy()
    a[axis], b[axis] = slice(None, -int(step[1:])), slice(int(step[1:]), None)
    return tuple(a), tuple(b)


def count(mask):
    return int(np.count_nonzero(mask))


def depth(d, fb, init, zs):
    z = fb/d
    for raw, orig in zip(init, zs, strict=True):
        z = np.where(d == raw, orig, z)
    return z


def point_zones(f):
    a, b = f["d0"], f["d1"]
    both = np.isfinite(a) & np.isfinite(b)
    high = both & (abs(a-b) > 4)
    low = both & ~high
    reverse = high & ((a > b) != f["selected"])
    need(not np.any(reverse & ~f["mixed"]), "a single sign must pick nearer")
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    ans = f["T"]
    outside = lambda val: low & ((val < lo-TOL) | (val > hi+TOL))
    need(not (low & ((ans < lo-2-TOL) | (ans > hi+2+TOL))).any(), "offset bound")
    belt = f["dist"] != 0
    zones = {"all": np.isfinite(a) | np.isfinite(b), "single": np.isfinite(a) ^ np.isfinite(b),
             "high": high, "high_mixed": f["mixed"], "high_reverse": reverse,
             "low": low, "belt": belt, "conflict": f["tied"],
             "outside_B": outside(f["B"]), "outside_T": outside(ans),
             "low_far_both": low & (abs(ans-a) > 1) & (abs(ans-b) > 1),
             "low_inside_far_both": low & (ans > lo+1) & (ans < hi-1),
             "low_abs_offset_gt1": low & (abs(f["delta"]) > 1),
             "low_incomplete": low & (~f["win0"] | ~f["win1"]),
             "low_dark": low & (f["e0"]+f["e1"] == 0)}
    for i in range(1, 5):
        zones[f"belt_{i}"] = abs(f["dist"]) == i
    return zones


def add_diagnostics(s, f, init, raw_err, errors, roi, zs_rows):
    zones = point_zones(f)
    a, b = init
    g0, g1 = [abs(x) > 1 for x in raw_err]
    good0 = np.isfinite(a) & ~g0
    good1 = np.isfinite(b) & ~g1
    t, hard = abs(errors["T"]) > 1, abs(errors["B"]) > 1
    for name, points in zones.items():
        z = points & roi
        row = dict(station=s, zone=name, n=count(z), any_good=count(z & (good0 | good1)),
                   both_good=count(z & good0 & good1), both_bad=count(z & g0 & g1),
                   T_bad_despite_good=count(z & (good0 | good1) & t),
                   T_bad_both_good=count(z & good0 & good1 & t),
                   T_rescue_B=count(z & hard & ~t), T_add_B=count(z & ~hard & t),
                   diff_T_B=count(z & (abs(f["T"]-f["B"]) > TOL)))
        for key in METHODS:
            row["bad_"+key] = count(z & (abs(errors[key]) > 1))
        zs_rows.append(row)
    return zones


def diagnostics_edges(pair, fine, raw, errors, zones, audit):
    # Partition edges by the highest-priority feature of either endpoint.
    a, b = slices("x4")
    valid = fine[a] & fine[b]
    used = np.zeros_like(valid)
    for key in ("high_reverse", "high_mixed", "high", "belt", "outside_B", "single", "all"):
        q = valid & ~used & (zones[key][a] | zones[key][b])
        used |= q
        row = dict(pair=pair, first_hit=key, n=count(q), edge_count=count(valid))
        for method in ("raw", "BE", "BA", "BW", "C", "B", "T"):
            err = raw if method == "raw" else errors[method]
            row[method+"_sum_mm"] = float(np.abs(err[b][q]-err[a][q]).sum()*1000)
        audit.append(row)
    need(np.array_equal(valid, used), "x4 partition")


def evaluate(pack, s, rows, transitions, details, edges):
    fb, old, f, init, zs, dt, zt, regions = pack
    val = [np.isfinite(h) for h in init]
    uni, both = val[0] | val[1], val[0] & val[1]
    h = {k: f[k] for k in METHODS}
    h.update({k: old[k] for k in OLD[2:]})
    for d in h.values():
        need(np.isfinite(d[regions["full"] & uni]).all(), "missing baseline")
    errors = {k: depth(d, fb, init, zs)-zt for k, d in h.items()}
    raw_err = [z-zt for z in zs]
    zones = add_diagnostics(s, f, init, raw_err, errors, regions["lower"], details)
    for i, suffix in enumerate(TAGS):
        pair = s+"_"+suffix
        use = uni if i == 2 else val[i]
        h["raw"] = old["L"] if i == 2 else init[i]
        h["pc"] = np.where(val[0], old["p0"], old["p1"]) if i == 2 else old["p"+str(i)]
        for key in ("raw", "pc"):
            errors[key] = depth(h[key], fb, init, zs)-zt
        baseline = np.where(val[0], raw_err[0], raw_err[1]) if i == 2 else raw_err[i]
        for area in AREAS:
            roi = regions[area]
            select = roi & use
            fine = select & (abs(baseline) <= 1) & (abs(h["raw"]-dt) <= 1)
            bad = select & (abs(baseline) > 1)
            denom = dict(pair=pair, area=area, n=count(select), n_f=count(fine), n_g=count(bad),
                         q=count(roi), both=count(roi & both), only30=count(roi & val[0] & ~val[1]),
                         only270=count(roi & ~val[0] & val[1]), none=count(roi & ~uni))
            sets = {}
            if i < 2:
                for direction in STEPS:
                    l, r = slices(direction)
                    sets[direction] = (l, r, fine[l] & fine[r])
                if area == "lower":
                    diagnostics_edges(pair, fine, baseline, errors, zones, edges)
            local = {}
            for key in ALL:
                err = errors[key]
                gap = abs(err)
                gross = gap > 1
                d = h[key]
                updated_fine = (gap <= 1) & (abs(d-dt) <= 1)
                row = dict(**denom, method=key, gross=count(select & gross),
                           fine=count(select & updated_fine), keep_bad=count(bad & gross),
                           gross_fine=count(bad & updated_fine),
                           new_bad=count(select & ~bad & gross), fine_bad=count(fine & gross),
                           fine_lost=count(fine & ~updated_fine),
                           changed=count(select & (abs(d-h["raw"]) > TOL)),
                           mae_mm=float(gap[select].mean()*1000),
                           mae_f_mm=float(gap[fine].mean()*1000),
                           px_mae=float(np.abs(d[select]-dt[select]).mean()))
                for direction in STEPS:
                    row[direction+"_n"] = row[direction+"_mm"] = None
                    if i < 2:
                        l, r, eligible = sets[direction]
                        row[direction+"_n"] = count(eligible)
                        row[direction+"_mm"] = float(abs(err[r][eligible]-err[l][eligible]).mean()*1000)
                local[key] = row
                rows.append(row)
            if area != "lower":
                continue
            for before, after in PAIRS:
                oldbad, newbad = abs(errors[before]) > 1, abs(errors[after]) > 1
                move = abs(h[before]-h[after]) > TOL
                xedges = xdiff = None
                if i < 2:
                    l, r, good = sets["x4"]
                    xedges = count(good & (move[l] | move[r]))
                    xdiff = local[after]["x4_mm"]-local[before]["x4_mm"]
                entry = dict(pair=pair, before=before, after=after, n=count(select),
                             changed=count(select & move),
                             rescued=count(select & oldbad & ~newbad),
                             added=count(select & newbad & ~oldbad),
                             fine_rescued=count(fine & oldbad & ~newbad),
                             fine_added=count(fine & newbad & ~oldbad),
                             mae_delta_mm=local[after]["mae_mm"]-local[before]["mae_mm"],
                             mae_f_delta_mm=local[after]["mae_f_mm"]-local[before]["mae_f_mm"],
                             x4_changed_edges=xedges, x4_delta_mm=xdiff)
                need(entry["added"]-entry["rescued"] == local[after]["gross"]-local[before]["gross"],
                     "contrast accounting")
                transitions.append(entry)

def average(numbers):
    nums = list(numbers)
    return math.fsum(nums)/len(nums)


def summarize(rows, transitions, edges):
    key = lambda row: (row["pair"], row["area"], row["method"])
    data = {key(r): r for r in rows}
    need(len(data) == len(rows) == 9*3*len(ALL), "size")
    with (E59/"trials.csv").open(encoding="utf8", newline="") as fp:
        prev = {key(r): r for r in csv.DictReader(fp)}
    ncheck = 0
    max_difference = 0.
    for (pair, area, method), r in data.items():
        old = prev[pair, area, method if method in OLD else "raw"]
        need(r["gross"] == r["keep_bad"]+r["new_bad"] and r["fine_bad"] <= r["new_bad"]
             and r["fine_bad"] <= r["fine_lost"] <= r["n_f"], "crossing")
        need(r["both"]+r["only30"]+r["only270"]+r["none"] == r["q"], "coverage")
        if pair.endswith("_U"):
            x, y = [data[pair[0]+"_"+tag, area, method] for tag in TAGS[:2]]
            need(r["n"] == x["n"]+y["n"]-r["both"], "union")
            if method not in ("raw", "pc"):
                need(max(x["gross"], y["gross"]) <= r["gross"] <= x["gross"]+y["gross"],
                     "union gross")
        for col, val in r.items():
            if col in ("pair", "area", "method") or val is None:
                continue
            if method not in OLD and col not in ("n", "n_f", "n_g", "both", "q", "only30",
                                                 "only270", "none") and not col.endswith("_n"):
                continue
            delta = abs(float(old[col])-val)
            need(delta < 1.e-9, f"{pair} {area} {method} {col} {delta}")
            max_difference = max(max_difference, delta)
            ncheck += 1
    pairs = [s+"_"+tag for s in "ABC" for tag in TAGS[:2]]
    stations = [s+"_U" for s in "ABC"]
    counters = ["n", "both", "n_f", "n_g", "gross", "fine", "fine_bad", "fine_lost",
                "keep_bad", "gross_fine", "new_bad", "changed"]
    def compact(group):
        stats = {k: sum(r[k] for r in group) for k in counters}
        for k in ("mae_mm", "mae_f_mm", "px_mae"):
            stats[k] = average(r[k] for r in group)
        stats["pooled_mae_mm"] = math.fsum(r["mae_mm"]*r["n"] for r in group)/stats["n"]
        if group[0]["x4_n"] is not None:
            for k in STEPS:
                stats[k+"_mm"] = average(r[k+"_mm"] for r in group)
                stats[k+"_n"] = sum(r[k+"_n"] for r in group)
        return stats
    results = []
    for area in AREAS:
        for method in ALL:
            u = compact([data[p, area, method] for p in stations])
            g = compact([data[p, area, method] for p in pairs])
            row = dict(area=area, method=method, union_n=u["n"], union_gross=u["gross"],
                       union_mae_mm=u["mae_mm"], union_pooled_mm=u["pooled_mae_mm"], **g)
            results.append(row)
    t = {(r["area"], r["method"]): r for r in results}
    for area, counts in (("full", (1420202, 60121, 897069)), ("lower", (1348608, 47893, 861420))):
        need(tuple(t[area, "T"][k] for k in ("n", "n_g", "n_f")) == counts, "E059 fixed n")
    # Independent re-counts are compared only after our own rows and summaries are complete.
    parallel = read(HERE/"recount/independent.json")
    for s, root in parallel["stations"].items():
        for area, checkrow in root.items():
            u = data[s+"_U", area, "T"]
            need((u["n"], u["gross"]) == (checkrow["union"], checkrow["gross"]), "recount union")
            for light in TAGS[:2]:
                left = data[s+"_"+light, area, "T"]
                right = checkrow[light]
                need(left["x4_n"] == right["x4_n"] and abs(left["x4_mm"]-right["x4_mm"]) < 1.e-10,
                     "recount gap")
    for pair in pairs:
        selected = [r for r in edges if r["pair"] == pair]
        for method in ("raw", "BE", "BA", "BW", "C", "B", "T"):
            r = data[pair, "lower", method]
            need(sum(e["n"] for e in selected) == r["x4_n"] and
                 abs(sum(e[method+"_sum_mm"] for e in selected)/r["x4_n"]-r["x4_mm"]) < 1.e-10,
                 "edge sum")
    p = t["lower", "T"]
    deltas = {pair: data[pair, "lower", "T"]["mae_f_mm"]-data[pair, "lower", "pc"]["mae_f_mm"]
              for pair in pairs}
    guards = dict(reduce=10*p["gross"] <= 3*p["n_g"],
                  precision=p["mae_f_mm"] <= t["lower", "pc"]["mae_f_mm"]+.1,
                  protect=max(deltas.values()) <= 1.,
                  union=all(p[k] <= min(t["lower", j][k] for j in ("F", "H"))
                            for k in ("union_gross", "union_mae_mm")))
    passed = p["union_gross"] <= 5500 and p["x4_mm"] <= 5.6
    need(passed == parallel["summary"]["joint"], "recount decision")
    diffs = []
    for before, after in PAIRS:
        sub = [r for r in transitions if (r["before"], r["after"]) == (before, after)]
        v = [r for r in sub if r["pair"].endswith("_U")]
        w = [r for r in sub if not r["pair"].endswith("_U")]
        need(len(v) == 3 and len(w) == 6, "matched transition")
        diffs.append(dict(before=before, after=after,
                          **{"union_"+j: sum(r[j] for r in v)
                             for j in ("n", "changed", "rescued", "added")},
                          **{j: sum(r[j] for r in w) for j in ("fine_rescued", "fine_added",
                                                               "x4_changed_edges")},
                          mae_union_delta_mm=average(r["mae_delta_mm"] for r in v),
                          mae_f_delta_mm=average(r["mae_f_delta_mm"] for r in w),
                          x4_delta_mm=average(r["x4_delta_mm"] for r in w)))
    return results, diffs, dict(schema="R312.1", primary="T", area="lower", split="development",
                               union_gross=p["union_gross"], x4_mm=p["x4_mm"], joint=passed,
                               margin_count=5500-p["union_gross"], margin_mm=5.6-p["x4_mm"],
                               e059_guards=guards, e059_pass=all(guards.values()),
                               delta_pc_by_pair_mm=deltas, checked_e059_cells=ncheck,
                               max_abs_replay_difference=max_difference)


def run(polar, run59, pred, out):
    check(pred)
    manifest = provenance()
    rows, transitions, details, edges = [], [], [], []
    for s in "ABC":
        evaluate(station_files(polar, run59, pred, s), s, rows, transitions, details, edges)
        print("scored", s, flush=True)
    compact, diff, gates = summarize(rows, transitions, edges)
    need(provenance() == manifest, "score inputs changed")
    out.mkdir(exist_ok=False, parents=True)
    for name, values in (("trials", rows), ("summary", compact), ("contrast", diff),
                         ("transitions", transitions), ("zones", details), ("x4", edges)):
        csv_write(out/(name+".csv"), values)
    write(out/"decision.json", gates)
    manifest["reviews/R312/recount/independent.json"] = sha(HERE/"recount/independent.json")
    write(out/"manifest.json", dict(source=manifest,
          outputs={p.name: sha(p) for p in out.iterdir()}))
    print(gates)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("score.py POLAR E059_RUN PRED NEW_DEST")
    run(*map(Path, sys.argv[1:]))
