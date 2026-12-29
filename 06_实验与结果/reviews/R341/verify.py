"""R341 public checks and optional private replay/initial-centre diagnostics."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as r
from seal import ARMS, HERE, EVAL, sha, check, check_scorer, inventory


def close(a, b):
    check(math.isclose(float(a), float(b), abs_tol=1.e-8, rel_tol=2.e-10), (a, b))


def toy():
    # Reverse the input order. At the principal point the two non-negligible
    # contributions must be .5 and .25, at Z=2 and 6, respectively.
    f = dict(xyz=np.array([[0., 0., 6.], [0., 0., 2.], [0., 0., 1.]]),
             scale=np.full((3, 3), .001), quat=np.tile([1., 0., 0., 0.], (3, 1)),
             alpha=np.array([.5, .5, 1/256]), gray=np.array([.2, .8, 1.]))
    p = r.project(f, r.CTR)
    y, x = 192, 640
    for key, target in dict(alpha=.75, mean_m=10/3, depth_m=18/7,
                            invdepth=7/24).items():
        close(p[key][y, x], target)
    close(p["rgb"][y, x, 0], .45)
    check(p["alpha"][0, 0] == 0 and math.isnan(p["mean_m"][0, 0]), "empty")
    f["alpha"][:] = [0, .5, 0]
    right = r.project(f, r.CTR, right=True)["alpha"]
    check(np.unravel_index(right.argmax(), right.shape) == (y, round(x-r.F*r.B/2)),
          "right baseline")
    f["alpha"][:] = [.95, .98, .99]
    # 0.01 x 0.02 = 0.0002. Third event crosses cutoff, is not accumulated.
    close(r.project(f, r.CTR)["alpha"][y, x], .9998)
    q = np.array([[1., 0., 0., 1.]])
    check(np.allclose(r.covariance(q, np.array([[1., 2., 3.]]))[0],
                      np.diag([4., 1., 9.])), "wxyz")


def table(name, n):
    with (HERE/(name+".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == n, name)
    return rows


def public():
    meta = json.loads((HERE/"checks.json").read_bytes())
    lock = json.loads((HERE/"seal.json").read_bytes())
    outputs = json.loads((HERE/"hashes.json").read_bytes())
    check(sha(HERE/"seal.json") == meta["seal_sha256"], "sealed inputs")
    check(len(outputs) == 28 and len(set(outputs.values())) == 25 and
          outputs == lock["outputs"] and len(lock["files"]) == 77, "sealed outputs")
    for name, h in meta["files"].items():
        check(sha(HERE/name) == h, name)
    for key, d in lock["diagnostics"].items():
        if key.startswith("m3_"):
            check(d["z_mae"] < d["harm_mae"], "readout")
        elif key != "m1_cal":
            check(d["rgb_max"] < 1/255 and
                  all(d[k+"_neq"] == 0 for k in ("alpha", "invdepth", "mean_m", "depth_m")),
                  "M1 refold")
    g = {(a["method"], a["mode"], a["band"]): a for a in table("geometry", 171)}
    check(len(g) == 171 and set(key[0] for key in g) == set(outputs) | {"SGBM"}, "rows")
    keys = "tt_n n outside_n old_fine middle old_bad e4_n ef4_n".split()
    anchors = {"480": (49598, 49519, 79, 43116, 6403, 0, 49213, 41228),
               "672": (49558, 26141, 23417, 7587, 10769, 7785, 23368, 6550)}
    anchors["pooled"] = tuple(a+b for a, b in zip(*anchors.values()))
    for (name, mode, band), a in g.items():
        check(tuple(int(a[k]) for k in keys) == anchors[band], "denominators")
        check((a["complete_mm"] == "") == (int(a["missing"]) > 0), "incomplete")
        check(int(a["gt1"])+int(a["missing"]) == int(a["fail"]) ==
              int(a["fine_fail"])+int(a["middle_fail"])+int(a["still_fail"]), "fail")
        close(int(a["tt_n"])*float(a["tt_cap_mm"]),
              int(a["n"])*float(a["cap_mm"])+int(a["outside_n"])*float(a["outside_cap_mm"]))
        if band == "pooled":
            for den, v in (("n", "cap_mm"), ("old_fine", "fine_cap_mm"), ("e4_n", "e4_cap_mm"),
                           ("ef4_n", "ef4_cap_mm"), ("outside_n", "outside_cap_mm")):
                parts = (g[name, mode, b] for b in ("480", "672"))
                close(int(a[den])*float(a[v]), sum(int(i[den])*float(i[v]) for i in parts))
    base = g["SGBM", "original", "pooled"]
    for k, v in dict(fail=7785, complete_mm=605.216406050, fine_complete_mm=13.560566441,
                     e4_complete_mm=16.205680854, ef4_complete_mm=4.068917463,
                     cap_mm=129.930808665, px=10.7806608821).items():
        close(base[k], v)
    for row in table("paired", 36):
        if row["layer"] == "main":
            u, v = (g[row[key], "positive", "pooled"] for key in ("before", "after"))
            check(int(v["fail"])-int(u["fail"]) == int(row["damaged"])-int(row["rescued"]),
                  "paired count")
            close(float(v["cap_mm"])-float(u["cap_mm"]), row["cap_delta_mm"])
    photo = {(a["method"], a["side"], a["region"]): a for a in table("photos", 60)}
    check(len(photo) == 60, "photo keys")
    for (name, side, region), p in photo.items():
        close(-10*math.log10(float(p["mse"])), p["psnr_db"])
        if side == "left" and region == "crop":
            parts = (photo[name, side, k] for k in ("main", "rest"))
            close(int(p["valid"])*float(p["mse"]), sum(int(i["valid"])*float(i["mse"]) for i in parts))
    for a in table("occlusion", 57):
        check(sum(int(a[k]) for k in ("missing", "out_of_view", "hidden", "partial", "front"))
              == int(a["n"]) == 75660, "projected states")
    return lock, meta


def sampled_rows(args, score333, orig):
    # Independent integer-address tally, without geometry333's domain/score code.
    # Reuse only the signed input loader and the existing two-reader mask.
    ref = score333.fields(args.polar/"eval/A.npz", score333.REFERENCE,
                          ("q", "depth_m", "disparity_px"))
    v = np.r_[480:544, 672:736][:, None]
    u = np.arange(800, 1575)[None, :]
    q = ref["q"][v, u]
    check(np.all(score333.terrain()[v, u][q]), "Q is within TT here only")
    y, x = v-408, u-326
    t = ref["depth_m"][v, u].astype(float)
    d = orig[y, x].astype(float)
    m = q & (d > 0) & np.isfinite(d)
    z0 = np.divide(r.F*r.B, d, out=np.full_like(d, np.nan), where=m)
    fine = m & (abs(z0-t) <= 1) & (abs(d-ref["disparity_px"][v, u]) <= 1)
    old_bad = m & (abs(z0-t) > 1)
    pair = old_bad[:, :-4] & old_bad[:, 4:]
    e = z0-t
    check(pair.sum() == 6329 and (abs(e[:, 4:]-e[:, :-4])[pair] > 1).sum() == 3,
          "coarse edges")
    for a in table("geometry", 171):
        if a["band"] != "pooled":
            continue
        if a["method"] == "SGBM":
            z, ok = z0, m
        else:
            with np.load(args.sealed/(a["method"]+".npz"), allow_pickle=False) as b:
                z = b["z"][y, x].astype(float)
                alpha = b["alpha"][y, x]
            ok = (z > 0) & np.isfinite(z) & (alpha > 0) & (alpha <= 1)
            if a["mode"] == "half":
                ok &= alpha >= .5
        signed = z-t
        err = np.where(ok, abs(signed), np.inf)
        check(np.sum(err[m] > 1) == int(a["fail"]) and
              np.sum(err[q & ~m] > 1) == int(a["outside_fail"]), "direct failures")
        for mask, stem, edge in ((m, "", "e4_"), (fine, "fine_", "ef4_")):
            close(np.minimum(1., err[mask]).mean()*1000, a[stem+"cap_mm"])
            if ok[mask].all():
                close(err[mask].mean()*1000, a[stem+"complete_mm"])
            both = mask[:, 4:] & mask[:, :-4]
            available = ok[:, 4:] & ok[:, :-4]
            de = np.where(available, abs(signed[:, 4:]-signed[:, :-4]), np.inf)
            close(np.minimum(de[both], 1.).mean()*1000, a[edge+"cap_mm"])
            if available[both].all():
                close(de[both].mean()*1000, a[edge+"complete_mm"])


def replay(args, lock, meta):
    docs, current = inventory(args.m1, args.m3)
    check(check_scorer() == lock["scorer"] and current["files"] == lock["files"], "versions")
    for section, n in (("source", 18), ("objects", 2)):
        entries = docs["upstream"][section]
        check(len(entries) == n and all(len(h) == 64 and len(bytes.fromhex(h)) == 32
                                        for h in entries.values()), "upstream metadata")
    for name in ("hashes.json", "seal.json"):
        check(sha(args.sealed/name) == sha(HERE/name), name)
    for k, v in lock["outputs"].items():
        check(sha(args.sealed/(k+".npz")) == v, k)
    check(sha(args.result/"report.json") == meta["report_sha256"], "report")
    for name in list(meta["files"])+["checks.json"]:
        check(sha(args.result/name) == sha(HERE/name), name)
    sys.path.insert(0, str(EVAL))
    import score333
    orig = score333.fields(args.polar/"run/predictions/A_30.npz", score333.START,
                           ("disparity_px",))["disparity_px"][408:793, 326:1607]
    sampled_rows(args, score333, orig)
    paths = [("m1", args.m1/"field_1.npz", 6)] + [
        (k, args.m3/k/"init.npz", 3) for k in ARMS]
    addresses = {}
    for name, path, stride in paths:
        with np.load(path, allow_pickle=False) as a:
            xyz = a["xyz"].astype(float)
        px = r.F*xyz[:, :2]/xyz[:, 2, None] + r.CAL
        u, v = np.rint(px).astype(int).T
        err = abs(px-np.rint(px)).max()
        check(err < 1.e-4 and ((0 <= u) & (u < r.W) & (0 <= v) & (v < r.H)).all(),
              "centres")
        check((u % stride == stride//2).all() and (v % stride == stride//2).all(), "lattice")
        d = orig[v, u].astype(float)
        dd = abs(d-r.F*r.B/xyz[:, 2]).max()
        check((d > 0).all() and dd < 1.e-4, "prior")
        addresses[name] = np.unique(v*r.W+u)
        check(len(addresses[name]) == len(u), "duplicates")
        print(name, len(u), "centre and disparity max deviations (px)", err, dd)
    check(all(np.array_equal(addresses[k], addresses["fixed"]) for k in ARMS), "arms")
    check(not np.intersect1d(addresses["m1"], addresses["fixed"]).size, "disjoint")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("m1", "m3", "polar", "sealed", "result"):
        ap.add_argument("--"+key, type=Path)
    args = ap.parse_args()
    toy()
    lock, meta = public()
    print("synthetic and archive invariants OK")
    if any(vars(args).values()):
        check(all(vars(args).values()), "supply all replay paths")
        replay(args, lock, meta)
        print("private replay and initial centres OK")
