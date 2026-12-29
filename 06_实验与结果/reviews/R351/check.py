"""R351 public tests, optional private direct tally without R333 geometry calls."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse import FB, HERE, POST, R333, check, fuse, sha, view
from score import distances, preflight


def toy():
    d = dict(z=np.array([[1., 1., 1., 1., 1., 0.]]),
             alpha=np.array([[.5, .49, 1., 1., 1., 0.]]), image=np.zeros((1, 6)))
    w = dict(good=np.array([[1, 1, 1, 1, 0, 1]], bool),
             gate=np.array([[.5, .5, 0., 1., 0., .5]]),
             prior=FB/np.array([[1.5, 1.6, 2., 2., 1., 2.]]))
    for k, values in dict(Z=[1.25, 1.3, 1, 2, 1, 0], P=[1.2, 3.2/2.6, 1, 2, 1, 0],
                          J=[1.5, 1, 1, 1, 1, 0], A=[1.25, 1, 1, 2, 1, 0],
                          L=[1.5, 1.6, 1, 2, 1, 0], K=[1.5, 1.6, 1, 2, 1, 0]).items():
        check(np.allclose(fuse(k, d, w)["z"], values, rtol=0, atol=1e-14), k)
    ends, outside, bound, error = distances(1., 2., 3., 4.)
    check((ends, outside, bound, error) == (1., 1., 2., 1.), "hull")


def rows(k):
    with (HERE/(k+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def archive():
    checks = json.loads((HERE/"checks.json").read_bytes())
    check(sha(HERE/"seal.json") == checks["seal"] and
          sha(HERE/"score.py") == checks["script"], "evaluation lock")
    lock = json.loads((HERE/"seal.json").read_bytes())
    check(sha(HERE/"fuse.py") == lock["builder"] and sha(HERE/"PLAN.md") == lock["plan"],
          "pre-score lock")
    for k, v in checks["tables"].items():
        check(sha(HERE/k) == v, k)
    for rule in ("E069", "strict"):
        tab = [a for a in rows("verdicts") if a["rule"] == rule]
        check(len(tab) == 12 and {a["method"] for a in tab if a["joint"] == "True"}
              == {"G", "J", "L"}, rule)
    for a in rows("paired"):
        check(int(a["g_rescues"])-int(a["g_harms"]) ==
              int(a["fail_method"])-int(a["fail_g"]), "failure identity")
    return checks


def verify(args, checks):
    d, g, w, hashes = preflight(args)
    for name in (*checks["tables"], "checks.json"):
        check(sha(args.result/name) == sha(HERE/name), name)
    sys.path.insert(0, str(R333))
    import score333 as s
    # Only the authenticated prior, reference and reader mask enter the direct tally.
    ys = np.r_[480:544, 672:736][:, None]
    xs = np.arange(800, 1575)[None, :]
    y, x = ys-408, xs-326
    b = s.fields(args.polar/"run/predictions/A_30.npz", s.START, ("disparity_px",))
    ref = s.fields(args.polar/"eval/A.npz", s.REFERENCE, ("q", "depth_m", "disparity_px"))
    prior = b["disparity_px"][ys, xs].astype(float)
    zt = ref["depth_m"][ys, xs].astype(float)
    qt = ref["q"][ys, xs] & s.terrain()[ys, xs]
    orig = np.isfinite(prior) & (prior > 0)
    z0 = np.divide(FB, prior, out=np.full_like(prior, np.nan), where=orig)
    main = qt & orig
    fine = main & (abs(z0-zt) <= 1) & (abs(prior-ref["disparity_px"][ys, xs]) <= 1)
    zd = d["z"][y, x].astype(float)
    zg = g["z"][y, x].astype(float)
    chosen = main & (abs(zd-z0) <= .5)
    check(np.all(chosen[fine]), "J preserves all original fine pixels")
    check(np.array_equal(w["good"][y, x][qt], orig[qt]), "prior address")
    print("J original count, retained D, switched fine, max fine disagreement (m):",
          int(chosen.sum()), int((main & ~chosen).sum()), int((chosen & fine).sum()),
          float(abs(zd-z0)[fine].max()))
    # Distance to the feasible segment via projection. No reference-based method is formed.
    gap = abs(zg-np.clip(zg, np.minimum(zd, z0), np.maximum(zd, z0)))
    interval_loss = np.where((zt-zd)*(zt-z0) <= 0, 0, np.minimum(abs(zt-zd), abs(zt-z0)))
    bh = next(a for a in rows("hull") if a["mode"] == "positive" and a["region"] == "main")
    for t, suffix in ((.001, "1mm"), (.0001, "0p1mm")):
        outside = main & (gap > t)
        check(outside.sum() == int(bh["outside_"+suffix]), "interval")
        check((outside & (abs(zg-zt) < interval_loss)).sum() ==
              int(bh["outside_better_"+suffix]), "better than interval")
    table = rows("scores")
    for k in ("SGBM", "D", "G", *POST):
        if k == "SGBM":
            z, alpha = z0, orig
        else:
            a = view(args.sealed/(k+".npz"), hashes[k])
            z, alpha = a["z"][y, x].astype(float), a["alpha"][y, x]
            if k in POST:
                check(np.array_equal(alpha, d["alpha"][y, x]), "coverage inheritance")
                check(np.array_equal(z[qt & ~orig], zd[qt & ~orig]), "off support")
                wt = w[dict(S="permuted", U="uniform").get(k, "gate")][y, x].astype(float)
                if k == "A":
                    wt[(alpha < .5) | (zd*alpha <= 1e-6)] = 0
                if k in ("K", "L", "R", "J"):
                    wt = dict(K=wt >= .5, L=wt > 0, R=orig, J=chosen)[k].astype(float)
                if k == "P":
                    expected = FB/(FB/zd[main]+wt[main]*(prior[main]-FB/zd[main]))
                else:
                    expected = zd[main]+wt[main]*(z0[main]-zd[main])
                check(np.allclose(z[main], expected, rtol=0, atol=1e-12), "formula "+k)
        for a in (r for r in table if r["method"] == k):
            mask = qt.copy()
            if a["band"] != "pooled":
                mask &= (ys >= int(a["band"])) & (ys < int(a["band"])+64)
            if a["support"] == "common":
                mask &= orig
                for field in (d, g):
                    mask &= (field["z"][y, x] > 0) & (field["alpha"][y, x] > 0)
                    if a["mode"] == "half":
                        mask &= field["alpha"][y, x] >= .5
            eligible = np.isfinite(z) & (z > 0) & (alpha > 0) & (alpha <= 1)
            if a["mode"] == "half":
                eligible &= alpha >= .5
            e = np.where(eligible, z-zt, np.nan)
            fe = fine & mask
            groups = dict(main=e[mask & orig], outside=e[mask & ~orig], tt=e[mask],
                          fine=e[fe], edge=(e[:, 4:]-e[:, :-4])[fe[:, 4:] & fe[:, :-4]])
            for tag, sample in groups.items():
                u = np.where(np.isfinite(sample), abs(sample), np.inf)
                check(u.size == int(a[tag+"_n"]) and
                      np.isfinite(u).sum() == int(a[tag+"_answered"]) and
                      (u > 1).sum() == int(a[tag+"_fail"]), "denominator or failures")
                if u.size:
                    close = math.isclose(1000*np.minimum(u, 1).mean(),
                                         float(a[tag+"_capped_mm"]), abs_tol=1e-7)
                    check(close, "cap "+tag)
                if u.size and np.isfinite(u).all():
                    check(math.isclose(1000*u.mean(), float(a[tag+"_complete_mae_mm"]),
                                       abs_tol=1e-7), "complete "+tag)
                else:
                    check(a[tag+"_complete_mae_mm"] == "", "missing")
    print(len(table), "score rows checked independently")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("run", "polar", "sealed", "result"):
        ap.add_argument("--"+name, required=False, type=Path)
    args = ap.parse_args()
    toy()
    a = archive()
    print("public tests passed")
    if any(vars(args).values()):
        check(all(vars(args).values()), "all replay paths required")
        verify(args, a)
