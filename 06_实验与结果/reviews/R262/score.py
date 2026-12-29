"""Score the R262 frozen counterfactuals, then aggregate paired risks and edge moments."""
from freeze import (np, TOPS, VIEWS, REC, HERE, ANCHORS, DX, DY, board, normalize, check,
                    read, verify, signature, write, digest, Path, sys)
import csv
from collections import defaultdict
from math import sqrt

LOCK = "80b82018bfd2cd8fd2a8a31153658e7ba8d7dc98ba22904515723432ef9bc44b"
INPUTS = {
    "E042/scores.json": "a9bc5601198bfe880bdb2cda86b26abaf889b2d40ede3ac3e5af69605b72fcbd",
    "E049/predictions.json": "ec6bb243e41a6ee0e411427fba47f306f3708c1891e9b525d8d9db2936edd71e",
    "E054/trials.csv": "8010009d8c72204973a9e3e7342f8ad05acc25c7b05091afed02f023289ea94d",
}
ARMS = "IQ IW IS H P M U".split()
PAIRS = ["IS-IW", "IW-IQ", "H-IW", "IS-H", "IS-P", "IS-M", "IS-U"]
ZONES = "all F J N D DN DJ D_inside".split()


def edge_sums(mask, h, error, iq, weights):
    n = mask.sum(1)
    x = np.log(np.where(mask, h, 1.))
    y = np.where(mask, error, 0.)
    a = x.sum(1)
    b = y.sum(1)
    xc = np.where(mask, x - (a / n.clip(1))[:, None], 0.)
    yc = np.where(mask, y - (b / n.clip(1))[:, None], 0.)
    return dict(edges=n, has_edge=n > 0, multi=n >= 2, x=a, y=b,
                xx=(x*x).sum(1), yy=(y*y).sum(1), xy=(x*y).sum(1),
                xc2=(xc*xc).sum(1), yc2=(yc*yc).sum(1), xcyc=(xc*yc).sum(1),
                h=np.where(mask, h, 0.).sum(1),
                better=(mask & (error < iq[:, None])).sum(1),
                **{key: np.where(mask, val, 0.).sum(1) for key, val in weights.items()})


def add(total, series, keep):
    total["n"] += int(keep.sum())
    for k, v in series.items():
        total[k] += float(v[keep].sum())


def measure(a, start, raw, q, fine, truth, fb, stats, edges, audit):
    active = a["active"]
    query = board(active)
    select = q[query]
    scored = q & query
    t = truth[scored]
    d0 = start[scored]
    r, c = np.nonzero(scored)
    check(len(select) == len(a["IW"]), "domain")
    p, k, h, far = (a[key][select] for key in ("p", "k", "h", "far"))
    live = k > 0
    F = fine[scored]
    jump = far.any(1)
    valid = np.pad(fine, 1)[r[:, None]+1+DY, c[:, None]+1+DX]
    check((~valid | live).all() and np.array_equal(valid[:, 0], F), "9 cells")
    D = valid.all(1)
    regions = dict(all=np.ones(len(t), bool), F=F, J=F & jump, N=F & ~jump, D=D,
                   DN=D & ~jump, DJ=D & jump, D_inside=D & (r > 16) & (r < 79))
    d = {key: a[key][select] for key in ARMS}

    def loss(value):
        if value.ndim == 1:
            return abs(np.where(value == d0, raw, fb / value) - t) * 1000.
        return abs(np.where(value == d0[:, None], raw[:, None], fb / value) - t[:, None]) * 1000.

    risk = {key: loss(x) for key, x in d.items()}
    count = a["shifts"][select]
    used = np.arange(7) < count[:, None]
    risk["P"] = np.where(used, risk["P"], 0.).sum(1) / count
    check(np.array_equal(count, np.maximum(1, live.sum(1) - 2)), "turns")
    w, s = normalize(k), normalize(k * h)
    gap = d["IS"] - d["IW"]
    delta = risk["IS"] - risk["IW"]
    slope = np.divide(delta, gap, out=np.zeros_like(delta), where=gap != 0)
    change = (s - w) * (p - p[:, :1])
    near = live & ~far
    near[:, 0] = False
    shifts = {key: np.where(mask, change, 0.).sum(1)
              for key, mask in (("near", near), ("far", far))}
    remainder = gap - shifts["near"] - shifts["far"]
    err = np.abs(remainder * slope)
    audit["max_residual_px"] = max(audit["max_residual_px"], float(abs(remainder).max(initial=0)))
    audit["max_residual_mm"] = max(audit["max_residual_mm"], float(err.max(initial=0)))
    check((abs(remainder) < 1e-7) & (err < 1e-6), "contribution remainder")
    risk.update(center_IW=w[:, 0], center_IS=s[:, 0], center_h=h[:, 0],
                near_mm=slope*shifts["near"], far_mm=slope*shifts["far"],
                near_px=shifts["near"], far_px=shifts["far"],
                harmed_mm=delta.clip(0), helped_mm=(-delta).clip(0),
                harm=delta > 1e-6, help=delta < -1e-6)
    for zone, take in regions.items():
        add(stats[zone], risk, take)

    # Compare virtual intersections with the central scan, keeping the depth
    # conversion continuous here. For the edge comparison use the same IQ law.
    abs_hit = abs(fb / p - t[:, None]) * 1000.
    for group, mask in (("outer", near | far), ("near", near), ("far", far)):
        moment = edge_sums(mask, h, abs_hit, abs_hit[:, 0], {"IW": w, "IS": s})
        for zone, take in regions.items():
            add(edges[zone, group], moment, take)


def join(key, polar, e49, pred, spec, views, init, refs, audit):
    info = views["views"][key]
    with np.load(verify(polar / "run/predictions" / (key+".npz"), info["sgbm_sha256"])) as a:
        start = a["disparity_px"].astype(float)
        z = a["depth_m"].astype(float)
    with np.load(verify(polar / "eval" / (key[0]+".npz"), refs[key[0]]["reference_sha256"])) as a:
        q = a["q"].astype(bool)
        truth = a["depth_m"].astype(float)
        dref = a["disparity_px"].astype(float)
    check((dref[q] > 0) & (truth[q] > 0), "reference")
    stats = defaultdict(lambda: defaultdict(float))
    edges = defaultdict(lambda: defaultdict(float))
    for top in TOPS:
        sl = slice(top, top + 96)
        tag = f"{key}_{top}"
        cam = spec["blocks"][tag]["cam"]
        fb = cam["fx"] * cam["baseline"]
        token = f"{key}_sgbm_{top}"
        with np.load(verify(e49 / token / "init.npz", init["blocks"][token]["files"]["init.npz"])) as a:
            active = a["mask"].astype(bool)
            raw = a["raw"][(board(active) & q[sl])[active]].astype(float)
        fine = (q[sl] & active & (abs(start[sl] - dref[sl]) <= 1) &
                (abs(z[sl] - truth[sl]) <= 1))
        with np.load(pred / (tag+".npz")) as a:
            check(np.array_equal(active, a["active"]), "E049 support")
            measure(a, start[sl], raw, q[sl], fine, truth[sl], fb, stats, edges, audit)
    for parent, left, right in (("F", "J", "N"), ("D", "DJ", "DN")):
        for name in stats[parent]:
            check(np.isclose(stats[parent][name], stats[left][name] + stats[right][name],
                             rtol=1e-11, atol=1e-7), "partition")
    return stats, edges


def means(s):
    n = s["n"]
    row = {name: val / n for name, val in s.items() if name != "n"}
    for key in PAIRS:
        x, y = key.split("-")
        row[key] = row[x] - row[y]
    return row


def edge_means(s):
    n = s["edges"]

    def corr(xy, xx, yy):
        return xy / sqrt(xx * yy) if xx > 0 and yy > 0 else None

    return dict(h=s["h"]/n, log_h=s["x"]/n, err_mm=s["y"]/n, beat_center=s["better"]/n,
                share_IW=s["IW"]/s["n"], share_IS=s["IS"]/s["n"],
                r=corr(s["xy"] - s["x"]*s["y"]/n, s["xx"] - s["x"]**2/n, s["yy"] - s["y"]**2/n),
                within=corr(s["xcyc"], s["xc2"], s["yc2"]))


def summarize(raw, group, zone, edge):
    key = "edges" if edge else "n"
    vals = [x for x in raw if x[key]]
    total = {k: sum(row[k] for row in raw) for k in raw[0]}
    row = dict(group=group, zone=zone, pairs=len(vals), n=int(total["n"]))
    if edge:
        row.update(edge=edge, edges=int(total["edges"]), has_edge=int(total["has_edge"]),
                   multi=int(total["multi"]))
    else:
        row["sum_IS-IW_m"] = (total["IS"] - total["IW"]) / 1000.
    if not vals:
        return row
    func = edge_means if edge else means
    if group.endswith("_equal"):
        parts = [func(x) for x in vals]
        for name in parts[0]:
            col = [x[name] for x in parts]
            row[name] = None if None in col else sum(col) / len(col)
    else:
        row.update(func(total))
    return row


def table(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(polar, e49, pred, dest):
    lock = read(HERE / "lock.json", LOCK)
    check(lock["anchors"] == ANCHORS and lock["program"] == signature(), "lock")
    spec, views = [read(REC / k, v) for k, v in ANCHORS.items()]
    check(set(spec["blocks"]) == set(lock["blocks"]), "blocks")
    for tag, item in lock["blocks"].items():
        verify(pred / (tag+".npz"), item["sha256"])
        check(item["count"] == spec["blocks"][tag]["queries"], "count")
    refs = read(REC / "E042/scores.json", INPUTS["E042/scores.json"])
    init = read(REC / "E049/predictions.json", INPUTS["E049/predictions.json"])
    trial = "E054/trials.csv"
    with verify(REC / trial, INPUTS[trial]).open(encoding="utf8") as f:
        baseline = {(r["pair"], r["layer"], r["mode"]): r for r in csv.DictReader(f)}
    scores, edges = {}, {}
    audit = dict(max_residual_px=0., max_residual_mm=0., max_mae_diff_m=0., anchors=INPUTS, lock=LOCK)
    for k in VIEWS:
        scores[k], edges[k] = join(k, polar, e49, pred, spec, views, init, refs, audit)
        for zone, layer in [("F", "fine"), ("all", "all")]:
            data = scores[k][zone]
            for arm in ["IQ", "IW", "IS"]:
                ref = baseline[k, layer, arm]
                diff = abs(data[arm] / data["n"] / 1000. - float(ref["mae"]))
                audit["max_mae_diff_m"] = max(audit["max_mae_diff_m"], diff)
                check(data["n"] == int(ref["n"]) and diff < 1e-9, "E054 score")
        print(k, "baseline ok", flush=True)
    groups = {k: [k] for k in VIEWS}
    for prefix, keys in (("rest", [k for k in VIEWS if k != "B_30"]), ("six", VIEWS)):
        groups[prefix + "_equal"] = groups[prefix + "_pooled"] = keys
    rows, detail = [], []
    for group, keys in groups.items():
        for zone in ZONES:
            rows.append(summarize([scores[k][zone] for k in keys], group, zone, None))
            for edge in ("outer", "near", "far"):
                detail.append(summarize([edges[k][zone, edge] for k in keys], group, zone, edge))
    dest.mkdir(parents=True)
    table(dest / "risk.csv", rows)
    table(dest / "edges.csv", detail)
    audit.update({file: digest(dest / file) for file in ("risk.csv", "edges.csv")})
    write(dest / "audit.json", audit)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
