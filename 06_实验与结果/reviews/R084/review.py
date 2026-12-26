"""R084: immutable public receipt diagnostics, no image reader, scoring or estimator."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from itertools import groupby
import json
import math
import os
from pathlib import Path
import subprocess
import sys

for name in ("OPENBLAS", "OMP", "BLIS", "NUMEXPR", "MKL"):
    os.environ[name+"_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extras import local_contrast, map_svg
ROOT = HERE.parents[2]
REV = "d7a0816e20c7db3f8305e060e7c68f1aa9549d01"
SEALED = "06_实验与结果/replication/E022/sealed"
TREE = "26e472e59555e31acfdc937db468925b098e9b5b"
KEYS = [f"{x:03}" for x in range(1, 365)]
TABLES = {"04_月球数据/eimmart_region/centers.csv": "4d9e1f4491abd67cac07065bb09451c131dfd6a3",
          "04_月球数据/eimmart_region/edges.csv": "ddf3721b81e4f2243e8c7f5aac0d415876eebdf5",
          "04_月球数据/eimmart_orbit/station_windows.csv": "c11a2955ee431bffb48a055ec7212c06ab970076"}
DOMAINS = ("fixed", "common6", "common")
SECTIONS = {
    "location": ("east_m", "north_m"),
    "geometry": ("zero_box_margin_px", "box_n_64", "z_noise_m_per_px", "max_line_departure_px", "eccentric_px"),
    "sparse": ("native_n", "oriented_n", "inliers", "nearest_m", "line_nmad_px"),
    "peak": ("b_score", "i_score", "b_gap", "i_gap")}
MASKS = ("chosen", "dual", "dual_near", "triple_near", "sparse_near_b", "sparse_near_any_b")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return sha256(b).hexdigest()


def encoded(d):
    return (json.dumps(d, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()


def blobs():
    """Read only the fixed git objects, never working copies. Supply exactly one input set."""
    cmd = ["git", "--no-lazy-fetch", "--no-replace-objects"]
    tree = subprocess.check_output(cmd+["rev-parse", REV+":"+SEALED], cwd=ROOT)
    check(tree.decode().strip() == TREE, "sealed tree")
    names = [*TABLES, *(SEALED+"/"+key+".json" for key in ["prediction", *KEYS])]
    with subprocess.Popen(cmd+["cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            for name in names:
                p.stdin.write((REV+":"+name+"\n").encode())
                p.stdin.flush()
                oid, kind, size = p.stdout.readline().decode().split()
                check(kind == "blob" and 0 < int(size) < 2_000_000 and
                      (name not in TABLES or oid == TABLES[name]), "object")
                raw = p.stdout.read(int(size))
                check(len(raw) == int(size) and p.stdout.read(1) == b"\n", "short blob")
                yield raw
        finally:
            p.stdin.close()
        check(p.wait() == 0, "git read")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def peak(d):
    return bool(d) and finite(d.get("bias_px")) and finite(d.get("height_m"))


def near(a, b):
    return peak(a) and peak(b) and abs(a["bias_px"]-b["bias_px"]) <= 1 and abs(a["height_m"]-b["height_m"]) <= 20


def diagnostics(r, center, camera):
    s = r["sensor"]
    x = r["result"]
    sp = x["sparse"]
    d = sp.get("diagnostics", {})
    vals = {k: float(camera[k]) for k in ("zero_box_margin_px", "box_n_64", "z_noise_m_per_px",
                                          "max_line_departure_px", "angle_deg", "zero_center_margin_px")}
    vals.update({k: d.get(k) for k in (*SECTIONS["sparse"], "merged_n")})
    vals.update(east_m=float(center["east_m"]), north_m=float(center["north_m"]),
                eccentric_px=max(abs(float(camera["s"+j])-2523.5) for j in "12"),
                fraction_px=max(abs(float(camera["l"+j])-round(float(camera["l"+j]))) for j in "12"),
                strip_missing_max=2000000-min(s["finite"]), support=sp.get("support"),
                competitor_gap=x.get("competitor_gap"))
    b, i = (x["modes"][key] for key in ("balanced", "intensity"))
    check(all(peak(p) for mode in (b, i) for p in mode["refined"]), "bad refinement")
    check(len(b["refined"]) == len(i["refined"]) == 5 and x["status"] == b["status"]
          and x["chosen"] == (b["refined"][0] if x["status"] == "ok" else None), "recorded modes")
    check(len(s["finite"]) == 2 and all(0 <= n <= 2_000_000 for n in s["finite"]), "finite count")
    sp_ok = sp["status"] == "ok" and peak(sp)
    for key, mode in (("b", b), ("i", i)):
        top = next(iter(mode["refined"]), {})
        for field in ("gap", "edge_m", "n_heights", "n_evaluated"):
            vals[key+"_"+field] = mode.get(field)
        vals[key+"_score"] = top.get("score")
        vals[key+"_bias_px"] = top.get("bias_px")
        vals[key+"_abs_bias_px"] = abs(top["bias_px"]) if top else None
        if top and sp_ok:
            delta = top["bias_px"]-sp["bias_px"]
            vals[key+"_minus_sparse_px"] = delta
            vals[key+"_vs_sparse_abs_px"] = abs(delta)
            vals[key+"_vs_sparse_abs_m"] = abs(top["height_m"]-sp["height_m"])
    a, z = (next(iter(m["refined"]), {}) for m in (b, i))
    if a and z:
        vals["bi_abs_px"] = abs(a["bias_px"]-z["bias_px"])
        vals["bi_abs_m"] = abs(a["height_m"]-z["height_m"])
    if sp_ok:
        vals["sparse_bias_px"] = sp["bias_px"]
        if peak(x.get("chosen")):
            vals["chosen_vs_sparse_abs_m"] = abs(x["chosen"]["height_m"]-sp["height_m"])
    two = near(a, z)
    any_b = next((j for j, p in enumerate(b["refined"], 1) if sp_ok and near(p, sp)), None)
    return dict(orbit=int(center["orbit"]), status=x["status"], b_status=b["status"], i_status=i["status"],
                sparse=sp["status"], comparison=sp.get("comparison"), reject=x["status"] != "ok",
                chosen=peak(x.get("chosen")), dual=bool(a and z), dual_near=two, evaluable=sp_ok and bool(a and z),
                triple_near=two and sp_ok and near(a, sp) and near(z, sp),
                sparse_near_b=any_b == 1, sparse_near_any_b=any_b is not None, first_rank=any_b,
                b_lines=[p["bias_px"] for p in b["refined"]], values=vals)


def eligibility(r, edges):
    spots = {spot["key"]: spot for spot in r["spots"]}
    original = {(a, b): den for a, b, den in edges}
    check(len(spots) == len(r["spots"]) and list(spots) == r["binding"]["position"]["point_keys"]
          and len(original) == len(edges) == len(r["same_edges"])
          and original == {(e["key_a"], e["key_b"]): e["inv_weight"] for e in r["same_edges"]}, "same edges")
    counts = Counter()
    weights = defaultdict(Fraction)
    for a, b, den in edges:
        check(a.rsplit("/", 1)[0] == b.rsplit("/", 1)[0], "frame")
        active = True
        for f in ("all", *DOMAINS):
            full = f == "all" or all(spots[k][f]["disc_full"] is True for k in (a, b))
            check(not full or active, "non-nested")
            active = full
            if full:
                counts[f] += 1
                weights[f] += Fraction(1, den)
    return counts, weights


def load():
    stream = blobs()
    tables = {k: next(stream) for k in TABLES}
    raw = next(stream)
    manifest = json.loads(raw)
    job = manifest["job"]
    h = manifest["job_sha256"]
    check(manifest["schema"] == "E022.image-only.1" and digest(encoded(job)) == h and
          [x["key"] for x in manifest["records"]] == KEYS, "seal")
    for path, source in tables.items():
        check(digest(source) == job["prediction"][path], "table pins")
    centers, pairs, camera = [list(csv.DictReader(StringIO(b.decode("utf-8-sig")))) for b in tables.values()]
    edges = defaultdict(list)
    for e in pairs:
        if e["kind"] == "same":
            edges[e["window"]].append((e["a"], e["b"], int(e["weight_denominator"])))
    records = []
    for item, site, geo, payload in zip(manifest["records"], centers, camera, stream, strict=True):
        check(digest(payload) == item["receipt_sha256"], "receipt")
        r = json.loads(payload)
        b = r["binding"]
        p = b["position"]
        name = site["window"]
        check(item["key"] == p["key"] and name == item["site"] == geo["site"] == p["site"]
              and item["status"] == r["result"]["status"] and b["job_sha256"] == h
              and digest(encoded(b)) == r["signature"] and p["orbit"] == int(site["orbit"]) == int(geo["orbit"])
              and p["same_edges"] == int(site["same"]) == len(edges[name])
              and float(geo["lon_e_deg"]) == float(site["lon_e"]) == p["lon_E"]
              and float(geo["lat_n_deg"]) == float(site["lat_n"]) == p["lat_N"], "station")
        row = diagnostics(r, site, geo)
        row["counts"], row["weights"] = eligibility(r, edges[name])
        check(not row["reject"] or not row["counts"]["fixed"], "refused with disk")
        records.append(row)
    check(all(r["weights"]["all"] == Fraction(1, 364) for r in records), "same-frame window weights")
    check(len(edges) == len(records) == 364 and sum(r["reject"] for r in records) == 57 and
          sum(r["counts"]["all"] for r in records) == 5648, "coverage")
    return records, dict(commit=REV, tree=TREE, prediction_sha256=digest(raw),
                         input_sha256={p: digest(b) for p, b in tables.items()})


def vector(records, field):
    return np.array([r["values"].get(field) for r in records], dtype=float)


def quartiles(v):
    order = np.argsort(v, kind="stable")
    labels = np.empty(len(v), dtype=int)
    labels[order] = 1+4*np.arange(len(v))//len(v)
    return labels


def metrics(records):
    y = np.array([r["reject"] for r in records])
    tr = np.array([r["orbit"] for r in records])
    xy = np.stack([vector(records, c) for c in SECTIONS["location"]], axis=1)
    ns, ew = quartiles(xy[:, 1]), quartiles(xy[:, 0])
    distance = np.linalg.norm(xy[:, None]-xy[None, :], axis=2)
    return y, tr, xy, ns, ew, distance


def subsets(records, y, tr, ns, ew):
    yield "all", "all", np.ones(len(y), bool)
    yield "outcome", "accepted", ~y
    yield "outcome", "rejected", y
    for kind, keys in (("status", np.array([r["status"] for r in records])),
                       ("orbit", tr), ("south_to_north", ns), ("west_to_east", ew)):
        for k in np.unique(keys):
            yield kind, str(k), keys == k


def rows_at(records, mask):
    return [records[i] for i in np.flatnonzero(mask)]


def mass(rows, key):
    return sum((r["weights"][key] for r in rows), Fraction())


def coverage(rows, kind, key):
    total = mass(rows, "all")
    lost = mass([r for r in rows if r["reject"]], "all")
    six = mass(rows, "common6")
    if kind == "orbit":
        check(len(rows) == 28 and total == Fraction(1, 13), "orbit weight")
    check(six+lost <= total, "service")
    reject = Counter(r["status"] for r in rows if r["reject"])
    rec = dict(group=kind, key=key, windows=len(rows), rejected=reject.total(),
               weak=reject["weak"], ambiguous=reject["ambiguous"], line_limit=reject["line_limit"],
               height_limit=reject["height_limit"], rate=reject.total()/len(rows),
               sparse_ok=sum(r["sparse"] == "ok" for r in rows),
               same=sum(r["counts"]["all"] for r in rows), original_share=float(total),
               rejected_share=float(lost), missing_after_ok_share=float(total-lost-six),
               served_fraction=float(six/total))
    for k in DOMAINS:
        rec[k+"_edges"] = sum(r["counts"][k] for r in rows)
        rec[k+"_share"] = float(mass(rows, k))
    for f in ("east_m", "north_m"):
        rec[f+"_min"], rec[f+"_max"] = vector(rows, f).min(), vector(rows, f).max()
    return rec


def shadow(rows, kind, key):
    for name in MASKS:
        yes = [r for r in rows if r[name]]
        no = [r for r in rows if not r[name]]
        gain = [r for r in yes if r["reject"]]
        loss = [r for r in no if not r["reject"]]
        available = [r for r in rows if (name not in MASKS[3:] or r["evaluable"])]
        yield dict(group=kind, key=key, criterion=name, windows=len(rows),
                   available=len(available), matches=len(yes), missing_reject=sum(r["reject"] for r in rows)-
                   sum(r["reject"] for r in available), missing_ok=len(loss)-
                   sum(not r["reject"] and not r[name] for r in available),
                   matched_reject=len(gain), omitted_ok=len(loss),
                   matched_reject_upper_share=float(mass(gain, "all")),
                   omitted_ok_observed_share=float(mass(loss, "common6")))


def summary(x):
    x = np.asarray(x).ravel()
    v = x[np.isfinite(x)]
    keys = ("min", "q25", "median", "q75", "max")
    return dict(n=len(v), missing=len(x)-len(v),
                **dict(zip(keys, np.percentile(v, (0, 25, 50, 75, 100)) if len(v) else [None]*5)))


def auc(x, y, tracks=None):
    a, b = y & np.isfinite(x), ~y & np.isfinite(x)
    u, v = x[a, None], x[b]
    wins = (u > v).astype(float)+.5*(u == v)
    if tracks is not None:
        wins = wins[tracks[a, None] == tracks[b]]
    return float(wins.mean()) if wins.size else None


def contrasts(records, y, tr):
    for k in sorted(set().union(*(r["values"] for r in records))):
        x = vector(records, k)
        row = {"field": k}
        for label, vals in (("ok", x[~y]), ("reject", x[y])):
            row.update({label+"_"+n: v for n, v in summary(vals).items()})
        drop = [auc(x[tr != o], y[tr != o]) for o in np.unique(tr)]
        drop = [z for z in drop if z is not None]
        yield dict(row, auc=auc(x, y), within_orbit=auc(x, y, tr),
                   drop_min=min(drop, default=None), drop_max=max(drop, default=None))


def adjacency(z):
    return (z[..., :-1] & z[..., 1:]).sum(axis=(-1, -2))


def longest(row):
    return max((sum(1 for _ in g) for flag, g in groupby(row) if flag), default=0)


def null_counts(obs, ref):
    return dict(observed=int(obs), reference_mean=float(np.mean(ref)),
                reference_025_975=np.percentile(ref, (2.5, 97.5)).tolist(),
                reference_ge=int(np.sum(np.asarray(ref) >= obs)), repetitions=len(ref))


def spatial(y, tr, xy, dist):
    tracks = np.unique(tr)
    order = np.lexsort((xy[:, 1], tr)).reshape(13, 28)
    check(np.all(tr[order] == tracks[:, None]), "track order")
    z = y[order]
    ridx = np.arange(len(y))
    closest = np.where(tr[:, None] == tr[None, :], np.inf, dist).argmin(axis=1)
    rng, shift = [np.random.default_rng(seed) for seed in (8401, 8402)]
    cross, along, run = [], [], []
    for _ in range(4096):
        sample = rng.permuted(z, axis=1)
        along.append(adjacency(sample))
        run.append(max(map(longest, sample)))
        temp = np.empty_like(y)
        temp[order] = np.take_along_axis(z, (np.arange(28)+shift.integers(28, size=(13, 1))) % 28, axis=1)
        cross.append(int((temp & temp[closest]).sum()))
    rows = []
    for k, idx, seq in zip(tracks, order, z):
        rows.append(dict(orbit=int(k), reject=int(seq.sum()), adjacent=int((seq[1:] & seq[:-1]).sum()),
                         longest=longest(seq), nearest_other_rejected=int((y[idx] & y[closest[idx]]).sum()),
                         north_order="".join("X" if f else "." for f in seq)))
    return rows, dict(adjacent=null_counts(adjacency(z), along),
                      conditional_expected=sum(int(n)*(int(n)-1) for n in z.sum(axis=1))/28,
                      longest=null_counts(max(map(longest, z)), run),
                      cross_directed=null_counts((y & y[closest]).sum(), cross),
                      directed_links=len(y), unique_pairs=len({tuple(sorted(p)) for p in zip(ridx, closest)}),
                      nearest_other_distance_m=summary(dist[ridx, closest]),
                      adjacent_distance_m=summary(dist[order[:, :-1], order[:, 1:]]))


def midrank(x, train):
    ref = np.sort(x[train][np.isfinite(x[train])])
    missing = ~np.isfinite(x)
    p = np.full(len(x), .5)
    if len(ref):
        p[~missing] = (np.searchsorted(ref, x[~missing], side="left")+
                       np.searchsorted(ref, x[~missing], side="right"))/(2*len(ref))
    return np.stack([p, missing], axis=1)


def predict(train, test, y, data=None):
    if data is None:
        return np.full(len(test), (int(y[train].sum())+1)/(len(train)+2))
    d = ((data[test, None, :]-data[train])**2).sum(axis=2)
    idx = train[np.argsort(d, axis=1, kind="stable")[:, :15]]
    return (y[idx].sum(axis=1)+1)/17


def loss(pred, labels):
    return float(np.mean((pred-labels)**2))


def transfer(records, y, tr, xy, ns, dist):
    folds, overall, priors = [], [], []
    sp = vector(records, "sparse_bias_px")
    for name, segments in (("orbit", tr), ("latitude", ns)):
        risks = {tag: np.full(len(y), np.nan) for tag in ("base", *SECTIONS)}
        for segment in np.unique(segments):
            test = np.flatnonzero(segments == segment)
            train = np.flatnonzero((segments != segment) & (dist[:, test].min(axis=1) >= 1000))
            check(len(train) >= 15 and not np.intersect1d(train, test).size, "insufficient training")
            check(np.isfinite(sp[train]).any(), "no sparse prior")
            prior = float(np.nanmedian(sp[train]))
            for j in test:
                priors.append((name, int(segment), int(j), prior))
            for tag in risks:
                data = None
                if tag == "location":
                    data = xy
                elif tag != "base":
                    data = np.hstack([midrank(vector(records, f), train) for f in SECTIONS[tag]])
                p = predict(train, test, y, data)
                risks[tag][test] = p
                folds.append(dict(scheme=name, holdout=int(segment), proxy=tag, train=len(train), test=len(test),
                                  rejected=int(y[test].sum()), prior_px=prior, brier=loss(p, y[test]),
                                  auc=auc(p, y[test])))
        for tag, pred in risks.items():
            check(np.isfinite(pred).all(), "missing fold")
            ff = [d for d in folds if d["proxy"] == tag and d["scheme"] == name]
            scores = [r["auc"] for r in ff if r["auc"] is not None]
            overall.append(dict(scheme=name, proxy=tag, folds=len(ff), auc_folds=len(scores),
                                brier=loss(pred, y), delta_vs_base=loss(pred, y)-loss(risks["base"], y),
                                macro_brier=float(np.mean([f["brier"] for f in ff])),
                                macro_auc=float(np.mean(scores)) if scores else None,
                                better_folds=sum(f["brier"] < loss(risks["base"][segments == f["holdout"]],
                                                                   y[segments == f["holdout"]]) for f in ff)))
    return folds, overall, priors


def prior_rows(records, priors):
    for scheme in ("orbit", "latitude"):
        centers = {i: p for s, _, i, p in priors if scheme == s}
        for outcome in ("ok", "rejected"):
            ids = [i for i, r in enumerate(records) if r["reject"] == (outcome == "rejected")]
            masks = [("all", ids)]
            if outcome == "rejected":
                masks += [("status_"+s, [i for i in ids if records[i]["status"] == s])
                          for s in sorted({records[i]["status"] for i in ids})]
            if scheme == "orbit":
                masks += [("orbit_"+str(o), [i for i in ids if records[i]["orbit"] == o])
                          for o in sorted({r["orbit"] for r in records})]
            for key, subset in masks:
                row = dict(scheme=scheme, outcome=outcome, group=key, n=len(subset))
                xs = [records[i] for i in subset]
                sparse = vector(xs, "sparse_bias_px")
                row["sp_n"] = int(np.isfinite(sparse).sum())
                for route in ("b", "i"):
                    delta = vector(xs, route+"_minus_sparse_px")
                    row[route+"_lt"] = int((delta < -1).sum())
                    row[route+"_in"] = int((abs(delta) <= 1).sum())
                    row[route+"_gt"] = int((delta > 1).sum())
                for ref, p in (("zero", np.zeros(len(xs))), ("held", np.array([centers[i] for i in subset]))):
                    row[ref+"_sp"] = int((abs(sparse-p) <= 1).sum())
                    row[ref+"_first"] = int((abs(vector(xs, "b_bias_px")-p) <= 1).sum())
                    row[ref+"_any"] = sum(any(abs(z-t) <= 1 for z in r["b_lines"]) for r, t in zip(xs, p))
                row["first_joint"] = sum(r["first_rank"] == 1 for r in xs)
                row["later_joint"] = sum(r["first_rank"] not in (None, 1) for r in xs)
                yield row


def csv_bytes(rows):
    rows = list(rows)
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: (f"{v:.10g}" if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
    return buf.getvalue().encode()


def run():
    rows, info = load()
    y, tr, xy, ns, ew, dist = metrics(rows)
    groups, counter = [], []
    for kind, name, mask in subsets(rows, y, tr, ns, ew):
        selected = rows_at(rows, mask)
        groups.append(coverage(selected, kind, name))
        if kind in ("all", "outcome", "status", "orbit"):
            counter.extend(shadow(selected, kind, name))
    states = ("status", "b_status", "i_status", "sparse", "comparison", "chosen")
    counts = Counter(tuple(r[k] for k in states) for r in rows)
    states_table = [dict(zip(states, values), n=n) for values, n in sorted(counts.items())]
    neighbors, spatial_info = spatial(y, tr, xy, dist)
    folds, comparison, priors = transfer(rows, y, tr, xy, ns, dist)
    report = dict(inputs=info, registration=["fb4ee65", "fc16ea2"], spatial=spatial_info,
                  unavailable_evidence="No pixels, labels or empirical scoring. No recovery claim.",
                  b_candidate_counts=dict(sorted(Counter(len(r["b_lines"]) for r in rows).items())),
                  first_joint_ranks=dict(sorted(Counter(str(r["first_rank"]) for r in rows).items())),
                  rejected_mass=str(mass(rows_at(rows, y), "all")), common6_mass=str(mass(rows, "common6")),
                  max_if_full_reject_recovery=float(mass(rows, "common6")+mass(rows_at(rows, y), "all")))
    outputs = {"status.csv": states_table, "groups.csv": groups, "contrasts.csv": contrasts(rows, y, tr),
               "shadow.csv": counter, "spatial.csv": neighbors, "folds.csv": folds, "transfer.csv": comparison,
               "prior.csv": prior_rows(rows, priors)}
    outputs["local_contrast.csv"] = local_contrast(rows, y, tr, dist)
    files = {k: csv_bytes(v) for k, v in outputs.items()}
    report["rejected_consensus"] = {
        "two_near_no_sparse": sum(r["reject"] and r["dual_near"] and not r["evaluable"] for r in rows),
        "two_near_sparse_far": sum(r["reject"] and r["dual_near"] and r["evaluable"] and not r["triple_near"]
                                   for r in rows),
        "triple_near": sum(r["reject"] and r["triple_near"] for r in rows),
        "not_two_near": sum(r["reject"] and not r["dual_near"] for r in rows)}
    check(sum(report["rejected_consensus"].values()) == 57, "partition")
    report["tables_sha256"] = {k: digest(raw) for k, raw in files.items()}
    files["map.svg"] = map_svg(rows, xy, ns)
    report["map_sha256"] = digest(files["map.svg"])
    files["summary.json"] = encoded(report)
    return files


if __name__ == "__main__":
    check(sys.argv[1:] in ([], ["--emit"]) and sys.flags.isolated and sys.dont_write_bytecode,
          "use -I -B -X utf8 review.py [--emit]")
    out = run()
    if sys.argv[1:]:
        check(not any((HERE/key).exists() for key in out), "will not replace evidence")
        for key, data in out.items():
            with (HERE/key).open("xb") as f:
                f.write(data)
    for key, data in out.items():
        check((HERE/key).read_bytes() == data, key+" drift")
    print("R084 OK", digest(out["summary.json"]))
