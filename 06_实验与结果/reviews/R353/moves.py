"""R353. Frozen high-weight selection, per-address error wins and paired 7x7 ZNCC."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edges import FB, HERE, LOCK, VIEWS, X, Y, case, inventory, mean, need, sha, write


def sample_corr(pair, y, x, d, sqrt_dn=False):
    """One centre displacement per patch. Reject broken support and flat patches."""
    left, right, valid_l, valid_r = pair
    h, w = left.shape
    need(y.shape == x.shape == d.shape and np.isfinite(d).all(), "centres")
    n = len(y)
    dy, dx = np.indices((7, 7)).reshape(2, -1)-3
    out = np.full(n, np.nan)
    support = np.zeros(n, bool)
    for start in range(0, n, 1024):
        ids = slice(start, start+1024)
        src = x[ids]-d[ids]
        j = np.floor(src).astype(np.int64)
        frac = (src-j)[:, None]
        yy = y[ids, None]+dy
        xx = x[ids, None]+dx
        rx = j[:, None]+dx
        rx1 = rx+(frac > 0)
        inside = ((yy >= 0) & (yy < h) & (xx >= 0) & (xx < w) & (rx >= 0) & (rx1 < w))
        # Clip only for safe lookup. Never rescue an out-of-view tap.
        yy = np.clip(yy, 0, h-1)
        xx, rx, rx1 = (np.clip(col, 0, w-1) for col in (xx, rx, rx1))
        a, b, c = (arr[yy, col].astype(float) for arr, col in ((left, xx), (right, rx),
                                                               (right, rx1)))
        ok = (inside & valid_l[yy, xx] & valid_r[yy, rx] & valid_r[yy, rx1] &
              np.isfinite(a) & np.isfinite(b) & np.isfinite(c)).all(axis=1)
        support[ids] = ok
        if not ok.any():
            continue
        a, b, c = (v[ok] for v in (a, b, c))
        if sqrt_dn:
            a, b, c = (np.sqrt(v/4095.) for v in (a, b, c))
        b += (c-b)*frac[ok]
        varying = (np.ptp(a, axis=1) > 0) & (np.ptp(b, axis=1) > 0)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        den = np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
        values = np.full(len(a), np.nan)
        np.divide((a*b).sum(axis=1), den, out=values, where=varying & (den > 0))
        out[ids][ok] = values
    need(np.all(abs(out[np.isfinite(out)]) <= 1+1.e-12), "correlation")
    return out, int((~support).sum()), int((support & ~np.isfinite(out)).sum())


def compare_photo(name, pair, y, x, d0, dg, rank_d, rank_z, scale):
    o, so, fo = sample_corr(pair, y, x, d0, scale == "sqrt")
    g, sg, fg = sample_corr(pair, y, x, dg, scale == "sqrt")
    a, b = np.isfinite(o), np.isfinite(g)
    common = a & b
    delta = g[common]-o[common]
    n = int(common.sum())
    need(n+int((~a).sum())+int((~b).sum())-int((~a & ~b).sum()) == len(y), "partition")
    need(so+fo == int((~a).sum()) and sg+fg == int((~b).sum()), "refusals")
    return dict(view=name, scale=scale, selected=len(y), both=n, old_only=int((a & ~b).sum()),
                g_only=int((~a & b).sum()), neither=int((~a & ~b).sum()),
                old_bad_support=so, old_flat=fo, g_bad_support=sg, g_flat=fg,
                old_mean=mean(o[common]), g_mean=mean(g[common]), mean_change=mean(delta),
                median_change=float(np.median(delta)) if n else None,
                up=int((delta > 0).sum()), tie=int((delta == 0).sum()), down=int((delta < 0).sum()),
                up_rate=mean(delta > 0), up_and_d_loss=int(((delta > 0) & (rank_d[common] < 0)).sum()),
                down_and_d_win=int(((delta < 0) & (rank_d[common] > 0)).sum()),
                up_and_z_loss=int(((delta > 0) & (rank_z[common] < 0)).sum()),
                down_and_z_win=int(((delta < 0) & (rank_z[common] > 0)).sum()))


def subset(main, w, valid, d0, dg):
    high = main & (w > .5)
    eligible = high & valid
    return high, eligible, eligible & (abs(dg-d0) >= .25)


def measure(item):
    name, main = item["name"], item["main"]
    gz, valid, _ = item["maps"]["G"]
    dg = np.divide(FB, gz, out=np.full_like(gz, np.nan), where=valid)
    high, eligible, use = subset(main, item["w"], valid, item["d0"], dg)
    iy, ix = np.nonzero(use)
    y, x = Y[iy, 0], X[0, ix]
    z0, zg = item["maps"]["SGBM"][0][use], gz[use]
    d0, dg = item["d0"][use], dg[use]
    refd, refz = item["t"][use], item["z"][use]
    n = len(dg)
    out = dict(view=name, main=int(main.sum()), high=int(high.sum()),
               high_g_missing=int((high & ~valid).sum()), high_answered=int(eligible.sum()),
               below_quarter=int(eligible.sum())-n, selected=n,
               selected_of_main=n/int(main.sum()) if main.any() else None,
               d_increase=int((dg > d0).sum()), d_decrease=int((dg < d0).sum()))
    rank = {}
    for label, ref, old, new, unit in (("d_px", refd, d0, dg, 1.), ("z_mm", refz, z0, zg, 1000.)):
        a, b = abs(old-ref), abs(new-ref)
        rank[label] = np.sign(a-b)
        out[label+"_win"] = int((a > b).sum())
        out[label+"_tie"] = int((a == b).sum())
        out[label+"_lose"] = int((a < b).sum())
        out[label+"_win_rate"] = mean(a > b)
        out[label+"_old_mae"] = mean(unit*a)
        out[label+"_g_mae"] = mean(unit*b)
        out[label+"_gain"] = mean(unit*(a-b))
    rd, rz = rank.values()
    for key_d, sd in (("win", 1), ("tie", 0), ("lose", -1)):
        for key_z, sz in (("win", 1), ("tie", 0), ("lose", -1)):
            out["d_"+key_d+"_z_"+key_z] = int(((rd == sd) & (rz == sz)).sum())
    # Test the reversal interval with the two reference columns, without replacing either.
    lo, hi = np.minimum(d0, dg), np.maximum(d0, dg)
    mid, harm = .5*(lo+hi), (2*lo*hi)/(lo+hi)
    out["opposite"] = int((rd*rz < 0).sum())
    out["in_reversal_interval"] = int(((refd < mid) & (refd > harm)).sum())
    out["max_closure_px"] = float(abs(FB/refz-refd).max()) if n else None
    photo = [compare_photo(name, item["pair"], y, x, d0, dg, rd, rz, scale)
             for scale in ("DN", "sqrt")]
    return out, photo


def main():
    ap = argparse.ArgumentParser()
    for k in ("polar", "run", "out"):
        ap.add_argument("--"+k, required=True, type=Path)
    args = ap.parse_args()
    lock, table = inventory(args.run)
    counts, corr = [], []
    for v in VIEWS:
        a, b = measure(case(args.run, args.polar, lock, v))
        need(a["main"] == int(table[v, "G", "bpooled", "main"]["n"]), "domain")
        counts.append(a)
        corr.extend(b)
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/"moves.csv", counts)
    write(args.out/"correlation.csv", corr)
    record = dict(manifest=LOCK, numpy=np.__version__, edges=sha(HERE/"edges.py"),
                  script=sha(HERE/"moves.py"),
                  tables={k: sha(args.out/k) for k in ("moves.csv", "correlation.csv")})
    with (args.out/"photo_checks.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(record, f, allow_nan=False, sort_keys=True, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
