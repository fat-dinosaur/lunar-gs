"""R351 geometry only. Refuse to open the reference until the whole batch checks."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse import HERE, POST, R333, SCORER, check, fuse, load, sha, valid, view


def rows_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                        for k, v in row.items()})


def preflight(args):
    lock = json.loads((HERE/"seal.json").read_bytes())
    check(sha(args.sealed/"seal.json") == sha(HERE/"seal.json"), "lock")
    d, g, weights, meta = load(args.run, args.polar)
    hashes = lock["outputs"]
    check(set(hashes) == {"D", "G", *POST} and
          dict(meta, builder=sha(HERE/"fuse.py"), outputs=hashes) == lock, "metadata")
    for k, h in hashes.items():
        got = view(args.sealed/(k+".npz"), h)
        want = d if k == "D" else g if k == "G" else fuse(k, d, weights)
        check(all(np.array_equal(got[x], want[x]) for x in got), "sealed method "+k)
    return d, g, weights, hashes


def summary(k, support, mode, band, r):
    main, fine, edge = r["main"], r["by_start"]["fine"], r["x4"]["fine"]
    row = dict(method=k, support=support, mode=mode, band=band)
    for tag, item in (("main", main), ("fine", fine), ("edge", edge),
                      ("outside", r["outside"]), ("tt", r["tt"])):
        for col in ("n", "answered", "fail", "capped_mm", "complete_mae_mm"):
            row[tag+"_"+col] = item[col]
        check(item["missing"]+item["gt1_answered"] == item["fail"], tag)
    row["fine_kept"] = fine["fine_hits"]
    row["fine_worse_lost"] = fine["worse_or_missing"]
    row["old_bad_still_fail"] = r["by_start"]["coarse"]["fail"]
    row["old_bad_to_fine"] = r["by_start"]["coarse"]["fine_hits"]
    check(row["tt_n"] == main["n"]+row["outside_n"], "partition")
    return row


def paired(k, mode, region, mask, z, ok, zg, vg, target):
    def cost(x, answer):
        e = np.where(answer[mask], abs(x[mask]-target[mask]), np.inf)
        return np.minimum(1., e), e > 1
    a, bad = cost(z, ok)
    b, failed_g = cost(zg, vg)
    common = ok[mask] & vg[mask]
    diff = abs(z[mask][common]-zg[mask][common])
    return dict(method=k, mode=mode, region=region, n=int(mask.sum()), both=len(diff),
                fail_method=int(bad.sum()), fail_g=int(failed_g.sum()),
                g_rescues=int((bad & ~failed_g).sum()), g_harms=int((~bad & failed_g).sum()),
                g_better=int((b < a).sum()), g_worse=int((b > a).sum()),
                g_minus_method_cap_mm=float(1000*(b-a).mean()) if a.size else None,
                g_depth_diff_over_1mm=int((diff > .001).sum()),
                mean_depth_abs_diff_mm=float(1000*diff.mean()) if diff.size else None)


def distances(d, original, g, target):
    low, high = np.minimum(d, original), np.maximum(d, original)
    endpoint = np.minimum(abs(g-d), abs(g-original))
    gap = np.maximum(0., np.maximum(low-g, g-high))
    bound = np.maximum(0., np.maximum(low-target, target-high))
    return endpoint, gap, bound, abs(g-target)


def hull(mode, region, mask, d, original, g, target):
    end, gap, bound, ge = distances(d[mask], original[mask], g[mask], target[mask])
    out = dict(mode=mode, region=region, n=len(end),
               min_convex_mae_mm=float(1000*bound.mean()) if len(end) else None,
               g_mae_mm=float(1000*ge.mean()) if len(end) else None)
    for name, eps in (("0p1mm", .0001), ("1mm", .001)):
        better = (gap > eps) & (ge < bound)
        out["away_from_both_"+name] = int((end > eps).sum())
        out["outside_"+name] = int((gap > eps).sum())
        out["outside_better_"+name] = int(better.sum())
        out["outside_better_total_m_"+name] = float((bound[better]-ge[better]).sum())
        out["outside_better_margin_"+name] = int(((gap > eps) & (bound-ge > eps)).sum())
    return out


def verdicts(rows):
    out = []
    db = {(a["method"], a["support"], a["mode"]): a for a in rows if a["band"] == "pooled"}

    def coverage(k, mode):
        return db[k, "fixed", mode]["main_answered"]

    def vector(k, scope, measure):
        p = db[k, scope, "positive"]
        return (p["fine_"+measure], p["edge_"+measure], p["main_fail"], p["main_capped_mm"])

    for name in ("SGBM", "D", "G", *POST):
        for label, metric in (("E069", "capped_mm"), ("strict", "complete_mae_mm")):
            counts = [coverage(name, m) for m in ("positive", "half")]
            # SGBM has no field alpha. Its own answer mask is unchanged in the second tally.
            cov = all(100*x >= 99*coverage("D", m) for m, x in zip(("positive", "half"), counts))
            p, e, f, cap = vector(name, "fixed", metric)
            dp, de, df, _ = vector("D", "fixed", metric)
            fine_ok = p is not None and p <= 14.5
            edge_ok = e is not None and e <= 5.2
            rel = (p is not None and e is not None and dp is not None and de is not None
                   and p <= .90*dp and e <= de and 100*f <= 105*df
                   and 100*counts[1] >= 99*coverage("D", "half"))
            dims = []
            for scope in ("fixed", "common"):
                for a, b in zip(vector(name, scope, metric), vector("G", scope, metric)):
                    dims.append((a, b))
            dims += [(-n, -coverage("G", mode)) for mode, n in zip(("positive", "half"), counts)]
            dominance = (all(x is not None and y is not None and x <= y for x, y in dims)
                         and any(x < y for x, y in dims))
            out.append(dict(method=name, rule=label, positive=counts[0], half_or_original=counts[1],
                            fine_mm=p, edge_mm=e, fail=f, main_cap_mm=cap,
                            fine_ok=fine_ok, edge_ok=edge_ok, fail_ok=f <= 5800, coverage_ok=cov,
                            joint=fine_ok and edge_ok and f <= 5800 and cov, relative_D=rel,
                            dominates_G=dominance))
    return out


def audit(args):
    d, g, w, hashes = preflight(args)
    sys.path.insert(0, str(R333))
    import score333 as s
    from geometry333 import validity, geometry

    scene = s.load_scene(args.polar)
    dom = scene.domains(scene.windows["pooled"])
    main, outside = dom["main"], dom["outside"]
    fine = main & scene.fine
    check((main.sum(), fine.sum(), (fine[:, 4:] & fine[:, :-4]).sum(), outside.sum())
          == (75660, 50703, 47778, 23496), "E069 support")
    check(np.all(w["good"][main]) and not w["good"][outside].any(), "eligible")
    rows, contrasts, bounds = [], [], []
    for half, mode in ((False, "positive"), (True, "half")):
        left, right = valid(d, half), valid(g, half)
        common = main & left & right
        gate0 = main & (w["gate"] == 0)
        regions = dict(main=main, common=common, gate0=gate0, gate_pos=main & ~gate0,
                       outside=outside, fine=fine)
        zd, zg = d["z"].astype(float), g["z"].astype(float)
        for label, mask in (("main", common), ("fine", common & fine),
                            ("gate0", common & gate0), ("gate_pos", common & ~gate0)):
            bounds.append(hull(mode, label, mask, zd, scene.start, zg, scene.z))
        for k in ("SGBM", "D", "G", *POST):
            if k == "SGBM":
                z, disp, ok = scene.start, scene.original, scene.s
            else:
                a = view(args.sealed/(k+".npz"), hashes[k])
                z = a["z"].astype(float)
                disp, choices = validity(z, a["alpha"], scene.fb)
                ok = choices[mode]
                check(np.array_equal(ok, valid(a, half)), "R333 answer")
                if k in POST:
                    check(np.array_equal(ok, left) and np.array_equal(z[outside], zd[outside]),
                          "post support")
            check(ok[common].all(), "common support")
            for band, wnd in scene.windows.items():
                r = geometry(scene, z, disp, ok, wnd)
                rows.append(summary(k, "fixed", mode, band, r))
            r = geometry(scene, z, disp, ok, common)
            rows.append(summary(k, "common", mode, "pooled", r))
            for label, mask in regions.items():
                contrasts.append(paired(k, mode, label, mask, z, ok, zg, right, scene.z))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in dict(scores=rows, paired=contrasts, verdicts=verdicts(rows), hull=bounds).items():
        rows_csv(args.out/(name+".csv"), data)
    checks = dict(seal=sha(HERE/"seal.json"), script=sha(HERE/"score.py"), scorer=SCORER,
                  reference=s.REFERENCE, labels=s.LABELS,
                  tables={p.name: sha(p) for p in sorted(args.out.glob("*.csv"))})
    with (args.out/"checks.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(checks, f, allow_nan=False, indent=1, sort_keys=True)
        f.write("\n")
    print("R351", len(rows), len(contrasts), len(bounds), sha(args.out/"checks.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("run", "polar", "sealed", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    audit(p.parse_args())
