"""R391. Offline paired evaluation. No trainer, no SGBM and no downloads."""
import csv
import sys
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit391 import HERE, np, FB, DELTA, ARMS, GATES, audit, read, save, require, digest
from single391 import cached, permission


def masks(layers):
    old, near, same = (layers[k] for k in ("old", "near", "same"))
    a, b = old[:, :-4], old[:, 4:]
    points = dict(all=np.ones_like(old), O=old, H=~old, nearH=~old & near, farH=~old & ~near,
                  sameH=~old & same, diffH=~old & ~same, contrast=layers["high"])
    edges = dict(all=np.ones_like(a), OO=a & b, HH=~(a | b), mix=a ^ b, contrast=layers["contrast"])
    return points, edges


def x4(z):
    return z[:, 4:]-z[:, :-4]


def mean(v):
    return float(np.mean(v)) if v.size else None


def summary(z, truth, mask, d=None, direct_d=None):
    va, vr = np.isfinite(z), np.isfinite(truth)
    known, both = mask & vr, mask & va & vr
    n, p = int(known.sum()), int(both.sum())
    diff = z[both]-truth[both]
    e = np.abs(diff)
    passes = int((e <= 10).sum())
    cost = float(np.minimum(e, 100.).sum()+100.*(n-p))
    quant = [None]*3 if not p else np.quantile(e, [.5, .95, 1.]).tolist()
    row = dict(N=int(mask.sum()), no_ref=int((mask & ~vr).sum()), ref=n,
               predicted=int((mask & va).sum()), missing=int((mask & ~va).sum()),
               both=p, lost=n-p, ok10=passes, fail10=p-passes, total_fail10=n-passes,
               rate10=passes/n if n else None, cap100=cost/n if n else None,
               bias_mm=mean(diff), mae_mm=mean(e), median_mm=quant[0], p95_mm=quant[1],
               max_mm=quant[2], below100=int((diff < -100).sum()), above100=int((diff > 100).sum()))
    if d is None:
        large = known & (abs(truth) > 10)
        row.update(relief_gt10=int(large.sum()), relief_missing=int((large & ~va).sum()),
                   flat_reverse=int((large & va & (z*truth <= 0)).sum()))
    else:
        # A code/16 exactly on a pixel boundary must not travel through two reciprocals.
        if direct_d is None:
            Dp = FB/z[both]
            dp = Dp-DELTA
        else:
            dp = direct_d[both]
            Dp = dp+DELTA
        Dr = d[both]+DELTA
        native, corrected = dp-d[both], Dp-Dr
        row.update(d_bias=mean(native), d_mae=mean(abs(native)), D_bias=mean(corrected),
                   D_mae=mean(abs(corrected)), d_pred=mean(dp), d_ref=mean(d[both]),
                   D_pred=mean(Dp), D_ref=mean(Dr))
        for px in (1, 2):
            count = int((abs(native) <= px).sum())
            row["ok_px"+str(px)], row["over_px"+str(px)] = count, p-count
    return row


def transition(x, y, truth, mask):
    """Paired change from x to y. Failures include unanswered pixels."""
    known = mask & np.isfinite(truth)
    a, b = np.isfinite(x) & known, np.isfinite(y) & known
    common = a & b
    ea, eb = abs(x-truth), abs(y-truth)
    good_a, good_b = a & (ea <= 10), b & (eb <= 10)
    gain, loss = good_b & ~good_a, good_a & ~good_b
    added, dropped = b & ~a, a & ~b
    value = dict(ref=int(known.sum()), common=int(common.sum()),
                 add=int(added.sum()), drop=int(dropped.sum()),
                 gain=int(gain.sum()), lose=int(loss.sum()),
                 new_good=int((gain & added).sum()), lost_good=int((loss & dropped).sum()),
                 net=int(gain.sum()-loss.sum()), flips=int(gain.sum()+loss.sum()),
                 common_ok_a=int((common & good_a).sum()), common_ok_b=int((common & good_b).sum()),
                 common_mae_a=mean(ea[common]), common_mae_b=mean(eb[common]),
                 common_cap_a=mean(np.minimum(ea[common], 100.)),
                 common_cap_b=mean(np.minimum(eb[common], 100.)),
                 common_shift_mm=mean(abs(y[common]-x[common])),
                 common_shift_gt10=int((common & (abs(y-x) > 10)).sum()))
    require(value["net"] == int(good_b.sum()-good_a.sum()), "paired arithmetic")
    return value


def comparisons():
    pairs = []
    for name in ARMS:
        direct = "nearest" if name == "repeat" else name
        pairs.extend([(direct, name+"0"), (direct, name+"60"), (name+"0", name+"60")])
    for suffix in ("", "0", "60"):
        for a, b in (("sparse", "swap"), ("nearest", "row"), ("sparse", "nearest"), ("sparse", "row")):
            pairs.append((a+suffix, b+suffix))
    for k in ("nearest", "row", "repeat"):
        for opponent in ("nearest", "row", "linear", "sparse"):
            pairs.append((opponent, k+"60"))
    pairs.extend([("nearest60", "repeat60"), ("repeat60", "row60"), ("nearest0", "repeat0"),
                  ("nearest", "linear"), ("row", "linear")])
    return list(dict.fromkeys(pairs))


def decision(points, edges):
    def hits(k):
        return points[k, "H"]["ok10"]
    drift = abs(hits("nearest60")-hits("repeat60"))
    outcomes = {}
    for name in ("nearest", "repeat", "row"):
        current = name+"60"
        own = "nearest" if name == "repeat" else name
        delta = {k: hits(current)-hits(k) for k in ("nearest", "row", "linear", name+"0")}
        regress = []
        for k in (own, name+"0"):
            if points[current, "O"]["ok10"] < points[k, "O"]["ok10"]:
                regress.append(k+"/O/ok10")
            for data, kind, groups in ((points, "point", ("all", "O", "H")),
                                       (edges, "x4", ("all", "OO", "contrast"))):
                for g in groups:
                    a, b = [data[j, g]["cap100"] for j in (k, current)]
                    if a is None or b is None or b > a:
                        regress.append(k+"/"+kind+"/"+g)
        require(points[current, "H"]["ref"] > 0, "empty primary")
        outcomes[name] = dict(gain_H=delta, exceeds=min(delta.values()) > drift,
                              regressions=regress, protected=not regress)
    return dict(drift_abs=drift, arms=outcomes,
                both_nearest_runs=all(outcomes[k]["exceeds"] and outcomes[k]["protected"]
                                      for k in ("nearest", "repeat")),
                all_three=all(v["exceeds"] and v["protected"] for v in outcomes.values()))


def make_tables(d, zsets, layers, direct):
    truth = FB/(d+DELTA)
    groups = masks(layers)
    rows = {k: [] for k in ("points", "edges", "paired")}
    decisions = {}
    for gate in GATES:
        summaries = []
        point = zsets[gate]
        for table, views, target, strata in (("points", point, truth, groups[0]),
                                             ("edges", {k: x4(z) for k, z in point.items()},
                                              x4(truth), groups[1])):
            keys = {}
            for key, z in views.items():
                for group, mask in strata.items():
                    row = summary(z, target, mask, d if table == "points" else None, direct.get(key))
                    rows[table].append(dict(gate=gate, method=key, group=group, **row))
                    keys[key, group] = row
                for col in ("N", "ref", "predicted", "both", "lost", "ok10"):
                    field = lambda g: keys[key, g][col]
                    if table == "points":
                        require(field("O")+field("H") == field("all") and
                                field("nearH")+field("farH") == field("H") and
                                field("sameH")+field("diffH") == field("H"), "point partitions")
                    else:
                        require(field("OO")+field("HH")+field("mix") == field("all"), "pairs")
            summaries.append(keys)
            for a, b in comparisons():
                for group, mask in strata.items():
                    delta = transition(views[a], views[b], target, mask)
                    require(delta["net"] == keys[b, group]["ok10"]-keys[a, group]["ok10"], "pair")
                    rows["paired"].append(dict(gate=gate, kind=table, before=a, after=b,
                                               group=group, **delta))
        decisions[gate] = decision(*summaries)
    decisions["reference"] = dict(crop_sha256=digest(d), known=int(np.isfinite(d).sum()),
                                  missing=int(np.isnan(d).sum()))
    return rows, decisions


def run(root, dest):
    permission()
    require(not dest.exists(), "fresh report directory")
    seal, zsets, layers, direct = audit(root)
    require(seal == read(HERE/"seal.json"), "prediction or grouping changed")
    require(read(HERE/"proof.json")["direct_native"] == {k: digest(v) for k, v in direct.items()},
            "direct disparity lock")
    d, receipt = cached(root/"R391")
    require(receipt == read(HERE/"receipt.json"), "receipt")
    rows, decisions = make_tables(d, zsets, layers, direct)
    dest.mkdir()
    for name, records in rows.items():
        with (dest/(name+".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    save(dest/"decision.json", decisions)
    print("Tables written", {name: len(v) for name, v in rows.items()})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("judge391.py ROOT NEW_DIR")
    run(Path(sys.argv[1]), Path(sys.argv[2]))
