"""Re-integrate the synthetic surfaces, separating measured fields from unavailable geometry."""
from disc import EPS, edge_summary, kernel, margin, value
from locked import METHODS, np, check, joined, table
from measure import store
from conditional import recover


def pair_rows(rec):
    pairs = []
    for p in rec["nominal"]["plane"]["edges"]:
        a, b = (p[k].split("/") for k in ("key_a", "key_b"))
        check(a[:2] == b[:2] and int(a[2]) < int(b[2]) and 20 <= p["baseline_m"] <= 100 and
              p["inv_weight"] > 0 and 0 <= p["bin15"] < 12, "edge layout")
        pairs.append({k: p[k] for k in ("key_a", "key_b", "bin15", "inv_weight", "baseline_m")})
    check(len({(p["key_a"], p["key_b"]) for p in pairs}) == len(pairs), "repeated pair")
    return pairs


def evaluate(cases, layout=None):
    spots, lines, summaries, bins = [], [], [], []
    for key, rec, maps, masks, truth, _ in cases:
        if layout is None:
            pos = recover(rec, maps, masks["common"])
            pairs = pair_rows(rec)
        else:
            pos, pairs = layout(rec)
        check(set(pos) == {e[k] for k in ("key_a", "key_b") for e in pairs}, "unused endpoint")
        coeff = {k: kernel(*xy) if xy is not None else None for k, xy in pos.items()}
        target = {k: value(truth, c) if c is not None else None for k, c in coeff.items()}
        for area in ("common", "fixed"):
            domain = masks[area]
            distance = {k: margin(domain, *xy) if xy is not None else None for k, xy in pos.items()}
            for method in METHODS:
                saved = rec["nominal"][method]
                old = {x["key"]: x["height_m"] for x in saved["endpoints"]}
                pred = {}
                for k in pos:
                    supported = distance[k] is not None and distance[k] > EPS
                    pred[k] = value(maps[method], coeff[k]) if supported else None
                    delta = pred[k]-target[k] if supported else None
                    mismatch = None
                    if area == "common":
                        check((old[k] is not None) == supported, "forecast spot support")
                        mismatch = old[k]-pred[k] if supported else None
                    spots.append(dict(case=key, domain=area, method=method, point=k,
                                      located=pos[k] is not None, support=supported if pos[k] is not None else None,
                                      clearance_m=distance[k], pred_m=pred[k], truth_m=target[k],
                                      err_m=delta, receipt_minus_calc_m=mismatch))
                rows = []
                for edge in pairs:
                    a, b = edge["key_a"], edge["key_b"]
                    located = pos[a] is not None and pos[b] is not None
                    both = pred[a] is not None and pred[b] is not None
                    d = float(np.linalg.norm(pos[b]-pos[a])) if located else None
                    actual = target[b]-target[a] if located else None
                    est = pred[b]-pred[a] if both else None
                    err = est-actual if both else None
                    rows.append(dict(case=key, domain=area, method=method, **edge,
                                     computed_distance_m=d, reference_delta_m=actual, estimate_delta_m=est,
                                     err_m=err, full=both if located else None))
                lines.extend(rows)
                summaries.append(dict(case=key, domain=area, method=method, n_spots=len(pos),
                                      located=sum(v is not None for v in pos.values()),
                                      spots_full=sum(v is not None for v in pred.values()),
                                      n_edges=len(rows), edges_full=sum(v["full"] is True for v in rows),
                                      edge_mae_weighted_m=edge_summary(rows)))
                if method == "plane" and area == "common":
                    for j in range(12):
                        group = [v for v in rows if v["bin15"] == j]
                        bins.append(dict(case=key, bin15=j, planned=len(group),
                                         unsupported=sum(v["full"] is False for v in group),
                                         unknown=sum(v["full"] is None for v in group)))
    return {"discs.csv": table(spots), "edges.csv": table(lines),
            "edge_summary.csv": table(summaries), "bearings.csv": table(bins)}


if __name__ == "__main__":
    import sys
    store(evaluate(joined()[0]), sys.argv[1:] == ["--create"])
    print("Conditional disk and edge checks complete")
