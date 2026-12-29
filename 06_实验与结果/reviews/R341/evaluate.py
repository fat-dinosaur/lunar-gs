"""Replay the immutable R333 scorer and expose paired, low-volume R341 tables."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seal import ARMS, STAGES, STEPS, EVAL, HERE, check_scorer, dump, inventory, sha
from render import check


def csv_out(root, name, rows):
    with (root/(name+".csv")).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in r.items()})


def geometry_rows(results):
    rows, occ = [], []
    denominators = {}
    for method, m in sorted(results.items()):
        for mode in (("original",) if method == "SGBM" else ("positive", "half")):
            all_z = m[mode]["depth"]
            for band in ("pooled", "480", "672"):
                r = all_z[band]
                point = r["main"]
                a, b, c = (r["by_start"][k] for k in ("fine", "middle", "coarse"))
                edge, fe = r["x4"]["main"], r["x4"]["fine"]
                s = r["outside"]
                for k in ("n", "missing", "answered", "gt1_answered", "fine_hits", "fail"):
                    check(a[k]+b[k]+c[k] == point[k], "strata")
                    check(point[k]+s[k] == r["tt"][k], "support partition")
                check(point["gt1_answered"]+point["missing"] == point["fail"], "rejection")
                for key in ("main", "tt", "outside", "q_s", "q"):
                    check(r[key]["n"] == denominators.setdefault((band, key), r[key]["n"]),
                          "method-dependent denominator")
                    if band == "pooled":
                        for k in ("n", "answered", "fail", "fine_hits"):
                            check(r[key][k] == all_z["480"][key][k]+all_z["672"][key][k], k)
                if mode == "half":
                    full = m["positive"]["depth"][band]
                    for x, y in ((point, full["main"]), (edge, full["x4"]["main"])):
                        check(x["fail"] >= y["fail"] and x["capped_mm"] >= y["capped_mm"],
                              "threshold monotonicity")
                rows.append(dict(
                    method=method, mode=mode, band=band, n=point["n"], missing=point["missing"],
                    gt1=point["gt1_answered"], fail=point["fail"], fail_rate=point["fail_rate"],
                    cap_mm=point["capped_mm"], complete_mm=point["complete_mae_mm"],
                    conditional_mm=point["conditional_mae_mm"], p50=point["conditional_p50_mm"],
                    p95=point["conditional_p95_mm"], px=point["conditional_mae_px"],
                    fine_hits=point["fine_hits"], better=point["better"],
                    worse_or_lost=point["worse_or_missing"], old_fine=a["n"],
                    fine_miss=a["missing"], fine_fail=a["fail"], fine_kept=a["fine_hits"],
                    fine_cap_mm=a["capped_mm"], fine_complete_mm=a["complete_mae_mm"],
                    fine_cond_mm=a["conditional_mae_mm"], protected=a["mean_protected"],
                    fine_worse_lost=a["worse_or_missing"], middle=b["n"], middle_fail=b["fail"],
                    old_bad=c["n"], still_fail=c["fail"], bad_to_fine=c["fine_hits"],
                    e4_n=edge["n"], e4_miss=edge["missing"], e4_cap_mm=edge["capped_mm"],
                    e4_complete_mm=edge["complete_mae_mm"], ef4_n=fe["n"],
                    ef4_cap_mm=fe["capped_mm"], ef4_complete_mm=fe["complete_mae_mm"],
                    outside_n=s["n"], outside_miss=s["missing"], outside_fail=s["fail"],
                    outside_cap_mm=s["capped_mm"], outside_complete_mm=s["complete_mae_mm"],
                    tt_n=r["tt"]["n"], tt_fail=r["tt"]["fail"], tt_cap_mm=r["tt"]["capped_mm"],
                    q_n=r["q"]["n"], q_s_n=r["q_s"]["n"]))
            photo = m[mode]["photo"]
            p = photo["main"]
            check(sum(v for k, v in p["states"].items() if k != "right_invalid_inside")
                  == p["projected"]["n"], "occlusion")
            occ.append(dict(method=method, mode=mode, n=p["projected"]["n"], **p["states"],
                            right_sample_cap=p["projected"]["capped"],
                            right_sample_mae=p["projected"]["conditional_mae"],
                            front_only_mae=p["front_only"]["conditional_mae"],
                            right_proxy_coverage=photo["right_proxy"]["coverage"],
                            right_proxy_cap=photo["right_proxy"]["capped"]))
    return rows, occ


def photos(scene, files, m1, m3, results):
    rows = []
    specs = [(f"m1_{s}_Z", m1, s) for s in STEPS]
    specs.extend((f"m3_{arm}_{stage}", m3/arm, stage) for arm in ARMS for stage in STAGES)
    for name, folder, stage in specs:
        for side in ("left", "right"):
            if side == "left":
                obs, mask = scene.left, scene.vl
                with np.load(files[name], allow_pickle=False) as f:
                    pred = f["image"].astype(float)
            else:
                obs, mask = scene.right, scene.vr
                if name.startswith("m1"):
                    raw = np.load(folder/f"render_{stage}_right.npy", allow_pickle=False)
                    pred = raw.mean(0, dtype=float).astype("<f4").astype(float)
                else:
                    with np.load(folder/(stage+"_right.npz"), allow_pickle=False) as f:
                        pred = f["image"].astype(float)
            check(pred.shape == obs.shape and np.isfinite(pred).all(), "render shape")
            regions = {"crop": mask}
            if side == "left":
                regions["main"] = mask & scene.domains(scene.windows["pooled"])["main"]
                regions["rest"] = mask & ~regions["main"]
            for region, support in regions.items():
                error = pred[support]-obs[support]
                mse = float((error**2).mean())
                mae = float(abs(error).mean())
                if side == "left" and region != "rest":
                    check(abs(mae-results[name]["left_fit"][region]["conditional_mae"]) < 1e-12,
                          "left MAE")
                rows.append(dict(method=name, side=side, region=region, valid=int(support.sum()),
                                 mae=mae, mse=mse, psnr_db=-10*math.log10(mse)))
    return rows


def witness(scene, files, results):
    """Post-hoc paired contrasts. Missing depths cost 1 m; grey errors are uncapped."""
    mask = scene.domains(scene.windows["pooled"])["main"]
    check(np.all(scene.vl[mask]), "left support")
    z, target = scene.z[mask], scene.left[mask]
    orig_fine = scene.fine[mask]

    def loss(name):
        with np.load(files[name], allow_pickle=False) as f:
            pred, alpha, image = (f[k][mask].astype(float) for k in ("z", "alpha", "image"))
        ok = np.isfinite(pred) & (pred > 0) & (alpha > 0) & (alpha <= 1)
        values = np.where(ok, abs(pred-z), np.inf)
        fixed = np.minimum(1., values)
        base = results[name]["positive"]["depth"]["pooled"]["main"]
        check(abs(1000*fixed.mean()-base["capped_mm"]) < 1e-9, "fixed cost")
        return fixed, values > 1, abs(image-target)

    pairs = [("m1_1_Z", "m1_1201_Z"), ("m1_601_Z", "m1_1201_Z"),
             ("m1_1201_Z", "m1_1201_H"), ("m1_1201_Z", "m1_cal_Z")]
    for arm in ARMS:
        prefix = "m3_"+arm
        pairs += [(prefix+"_init", prefix+"_final"), ("m1_1201_Z", prefix+"_final"),
                  (prefix+"_cal_Z", prefix+"_cal_H")]
    pairs += [("m3_fixed_final", "m3_adaptive_final"), ("m3_axis_final", "m3_adaptive_final")]
    rows = []
    for old, new in pairs:
        a, bad0, g0 = loss(old)
        b, bad1, g1 = loss(new)
        for label, ix in (("main", np.ones_like(z, bool)), ("fine", orig_fine)):
            delta = b[ix]-a[ix]
            brighter = g1[ix] < g0[ix]
            rows.append(dict(before=old, after=new, layer=label, n=int(ix.sum()),
                             cap_delta_mm=float(delta.mean()*1000),
                             rescued=int((bad0[ix] & ~bad1[ix]).sum()),
                             damaged=int((~bad0[ix] & bad1[ix]).sum()),
                             better=int((delta < 0).sum()), worse=int((delta > 0).sum()),
                             lower_abs_gray=int(brighter.sum()),
                             gray_better_depth_worse=int((brighter & (delta > 0)).sum()),
                             both_better=int((brighter & (delta < 0)).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    for key in ("m1", "m3", "polar", "sealed", "out"):
        ap.add_argument("--"+key, required=True, type=Path)
    args = ap.parse_args()
    frozen = json.loads((HERE/"seal.json").read_bytes())
    hashes = json.loads((HERE/"hashes.json").read_bytes())
    check(frozen["scorer"] == check_scorer() and frozen["outputs"] == hashes, "lock")
    check(inventory(args.m1, args.m3)[1]["files"] == frozen["files"], "inputs")
    files = {n: args.sealed/(n+".npz") for n in hashes}
    args.out.mkdir(exist_ok=False, parents=True)
    sys.path.insert(0, str(EVAL))
    import score333

    data = score333.batch(args.polar, files, hashes)
    check(data["checked_external_seal"] and data["prediction_sha256"] == hashes, "R333 batch")
    raw = args.out/"report.json"
    with raw.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    scene = score333.load_scene(args.polar)
    results = data["methods"]
    geom, occ = geometry_rows(results)
    csv_out(args.out, "geometry", geom)
    csv_out(args.out, "occlusion", occ)
    csv_out(args.out, "photos", photos(scene, files, args.m1, args.m3, results))
    csv_out(args.out, "paired", witness(scene, files, results))
    check(all(sha(files[k]) == v for k, v in hashes.items()), "prediction changed")
    dump(dict(report_sha256=sha(raw), files={p.name: sha(p) for p in args.out.glob("*.csv")},
              numpy=np.__version__, total=len(results), seal_sha256=sha(HERE/"seal.json"),
              inputs=data["input_sha256"], evaluator=data["evaluator_sha256"]),
         args.out/"checks.json")


if __name__ == "__main__":
    main()
