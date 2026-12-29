"""R258. Deterministic summaries from the frozen T11 development arrays."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path

for thread in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
    os.environ[thread + "_NUM_THREADS"] = "1"

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / "records"
TOPS = range(80, 1100, 192)
START, END = 400, 1904
AREAS = [(1, 1), (2, 15), (16, 63), (64, 255), (256, 1023), (1024, 96256)]
SPANS = [(1, 15), (16, 31), (32, 40), (41, 100), (101, 1504)]
TAGS = ["band", "roi", "no_scan", "non_q", "no_pred"]
FACTORS = ["I", "gx", "grad"]


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(path, digest):
    with path.open("rb") as file:
        need(hashlib.file_digest(file, "sha256").hexdigest() == digest, path.name)


def archive(path, digest):
    verify(path, digest)
    return np.load(path, allow_pickle=False)


def read(name):
    return json.loads((REC / name).read_text("utf8"))


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def locks():
    manifest = read("E053/manifest.json")
    for name, digest in manifest["inputs"].items():
        if name.endswith(("E042/scores.json", "E044/predictions.json", "E049/predictions.json")):
            verify(REC.parents[1] / name, digest)
    trials = REC / "E053/trials.csv"
    verify(trials, manifest["outputs"]["trials.csv"])
    old = {(r["pair"], r["mode"], r["layer"]): r for r in rows(trials)}
    review = {(r["pair"], r["layer"]): r for r in rows(HERE.parent / "R251/metrics.csv")}
    return read("E042/scores.json"), read("E044/predictions.json")["views"], \
        read("E049/predictions.json")["blocks"], old, review


def check(pair, a, old, review):
    g, p = a["gross"], a["p_gross"]
    for name in ("all", "fine", "gross", "smooth", "jump", "unknown"):
        subset = a[name]
        for method, err in (("raw", a["ez"]), ("photo", a["ep"])):
            r = old[pair, method, name]
            x = err[subset]
            need(len(x) == int(r["n"]) and (abs(x) > 1).sum() == int(r["gross"]),
                 (pair, name, method, "count"))
            if len(x):
                need(abs(x.mean() - float(r["bias"])) < 1e-10 and
                     abs(abs(x).mean() - float(r["mae"])) < 1e-10, (pair, name, method, "z"))
        if name in ("all", "fine", "gross"):
            r = review[pair, name]
            for k, group in dict(n=subset, rescued=g & ~p, both=g & p, new=p & ~g).items():
                need(int(r[k]) == (subset & group).sum(), (pair, name, k))


def reference(base, key, lock):
    with archive(base / "eval" / (key + ".npz"), lock[key]["reference_sha256"]) as f:
        return f["q"].astype(bool), f["depth_m"].astype(float), f["disparity_px"].astype(float)


def crop(t):
    return np.stack([t[y+16:y+80, START:END] for y in TOPS])


def pair_data(key, paths, lock, ref):
    base, photo, e49 = paths
    _, meta, blocks, old, review = lock
    info = meta[key]
    q, z, d = ref
    file = key + ".npz"
    with archive(base / "run/inputs" / file, info["input_sha256"]) as f:
        valid = f["valid_left"].astype(bool)
        image = np.sqrt(f["left"].astype(np.float32) / 4095.).astype(float)
        fb = float(f["K"][0, 0]) * float(f["baseline_m"])
    need(valid.shape == q.shape == (1216, 1936) and (z[q] > 0).all() and valid[q].all()
         and np.allclose(z[q]*d[q], fb, rtol=1e-12, atol=0), key)
    depth, disp = [], []
    for root, tag in ((base / "run/predictions", "sgbm_sha256"), (photo, "prediction_sha256")):
        with archive(root / file, info[tag]) as f:
            depth.append(f["depth_m"].astype(float))
            disp.append(f["disparity_px"].astype(float))
    live = np.isfinite(disp[0])
    need(all(np.array_equal(live, np.isfinite(v)) for v in depth + disp) and valid[live].all(),
         "finite support")
    raw = []
    for kind, start, zk in zip(("sgbm", "photo"), disp, depth, strict=True):
        z0 = np.full_like(z, np.nan)
        for y in TOPS:
            tag = f"{key}_{kind}_{y}"
            record = blocks[tag]
            sl = slice(y, y+96)
            with archive(e49 / tag / "init.npz", record["files"]["init.npz"]) as f:
                mask = f["mask"].astype(bool)
                need(np.array_equal(mask, live[sl]) and mask.sum() == record["kernels"] and
                     np.array_equal(f["start"], start[sl][mask].astype(np.float32)), tag)
                z0[sl][mask] = f["raw"]
        keep = crop(live & q)
        for data in (z0, zk):
            need(np.allclose(crop(data)[keep]*crop(start)[keep], fb, rtol=2e-7, atol=0)
                 and (crop(data)[keep] > 0).all(), "depth")
        err = crop(z0) - crop(z)
        need(np.array_equal(abs(err[keep]) > 1, abs((crop(zk)-crop(z))[keep]) > 1), "rounding")
        raw.append(err)
    # A missing in-band neighbour can indicate clipping. Reference jumps instead
    # follow E049 and consult Q neighbours even outside the scored strip.
    Q, has, scan = crop(q), crop(live), np.isfinite(crop(z))
    m = Q & has
    ez, ep = raw
    ed = crop(disp[0]) - crop(d)
    g, p = m & (abs(ez) > 1), m & (abs(ep) > 1)
    a = dict(all=m, q=Q, ez=ez, ep=ep, ed=ed, disp=crop(disp[0]), gross=g, p_gross=p,
             fine=m & ~g & (abs(ed) <= 1), rescued=g & ~p, both=g & p, I=crop(image),
             no_scan=~scan, non_q=scan & ~Q, no_pred=Q & ~has)
    need(np.array_equal(m | a["no_scan"] | a["non_q"] | a["no_pred"], np.ones_like(m)),
         "partition")
    full, jump = Q.copy(), np.zeros_like(m)
    for axis, name in ((1, "gx"), (0, "gy")):
        adjacent = []
        for step in (-1, 1):
            def offset(field):
                return crop(np.roll(field, step, axis=axis))
            ok = offset(q)
            full &= ok
            jump |= Q & ok & (abs(offset(z)-crop(z)) > .25)
            need(offset(valid)[m].all(), "gradient")
            adjacent.append(offset(image))
        a[name] = abs(adjacent[0] - adjacent[1])/2
    a.update(smooth=m & full & ~jump, jump=m & jump, unknown=m & ~full & ~jump,
             grad=np.hypot(a["gx"], a["gy"]))
    for f in FACTORS:
        need(np.isfinite(a[f][m]).all(), f)
        a["low_"+f] = m & (a[f] <= np.quantile(a[f][m], .25))
    check(key, a, old, review)
    return a


def label(a, mode):
    structure = ndimage.generate_binary_structure(3, 2 if mode == "eight" else 1)
    structure[[0, 2]] = False
    g = a["gross"]
    if mode == "signed":
        pos, n = ndimage.label(g & (a["ez"] > 0), structure)
        neg = ndimage.label(g & (a["ez"] < 0), structure)[0]
        labels = np.where(neg, neg+n, pos)
    else:
        labels = ndimage.label(g, structure)[0]
    need(np.array_equal(labels > 0, g), "connectivity")
    return labels, structure


def components(a, mode):
    g = a["gross"]
    lab, structure = label(a, mode)
    ix = lab[g] - 1
    bounds = ndimage.find_objects(lab)
    need(all(s[0].stop - s[0].start == 1 for s in bounds), "cross-band")
    h, w = [np.array([s[i].stop-s[i].start for s in bounds]) for i in (1, 2)]
    n = len(bounds)

    def count(sel):
        return np.bincount(ix[sel[g]], minlength=n)

    area = count(g)
    need((area <= w*h).all() and (area >= np.maximum(w, h)).all(), "box")
    _, y, x = np.nonzero(g)
    band = np.bincount(ix[(y == 0) | (y == g.shape[1]-1)], minlength=n) > 0
    roi = np.bincount(ix[(x == 0) | (x == g.shape[2]-1)], minlength=n) > 0
    touches = dict(band=band, roi=roi)
    for reason in TAGS[2:]:
        touches[reason] = count(ndimage.binary_dilation(a[reason], structure)) > 0
    inside = ~np.logical_or.reduce(list(touches.values()))
    outside = ~ndimage.binary_erosion(a["all"], structure)
    need(np.array_equal(inside, count(outside) == 0), "clipping")
    deep = count(a["ez"] > 0)
    saved = count(a["rescued"])
    dmin, dmax = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(dmin, ix, a["disp"][g])
    np.maximum.at(dmax, ix, a["disp"][g])
    c = dict(area=area, width=w, height=h, span=np.maximum(w, h), **touches, inside=inside,
             rescued=saved, mixed=(deep > 0) & (deep < area), split=(saved > 0) & (saved < area),
             range_px=dmax-dmin)
    if mode == "signed":
        need(not c["mixed"].any(), "sign")
    return c, {name: v[ix] for name, v in c.items()}


def quant(row, name, x, levels=(10, 50, 90)):
    for pct, value in zip(levels, np.percentile(x, levels), strict=True):
        row[name + str(pct)] = value


def collect(a):
    # Keep only scored cells for group summaries. Components remain labelled
    # on the unflattened mask, with the same ordering of gross cells.
    m = a["all"]
    fields = ("fine", "gross", "rescued", "both", "jump", "unknown", "smooth", "ez", "ed",
              *FACTORS, *("low_"+f for f in FACTORS))
    return {f: a[f][m] for f in fields}


def pools(groups):
    return {k: np.concatenate([d[k] for d in groups]) for k in groups[0]}


def sizes(out, key, mode, comp):
    for tag, ok in [("all", comp["area"] > 0), ("inside", comp["inside"])]:
        area = comp["area"]
        if not ok.any():
            continue
        row = dict(pair=key, mode=mode, subset=tag, blocks=ok.sum(), cells=area[ok].sum())
        for f in TAGS + ["mixed", "split"]:
            row[f+"_blocks"] = (ok & comp[f]).sum()
            row[f+"_cells"] = area[ok & comp[f]].sum()
        for f in ("area", "width", "height", "span", "range_px"):
            x = comp[f][ok]
            quant(row, f+"_b", x, (50, 90, 100))
            quant(row, f+"_c", np.repeat(x, area[ok]), (50, 90))
        out["sizes"].append(row)
        for f, bins in (("span", SPANS), ("area", AREAS)):
            need((comp[f] <= bins[-1][1]).all(), f)
            for lo, hi in bins:
                take = ok & (comp[f] >= lo) & (comp[f] <= hi)
                if not take.any():
                    continue
                out["bins"].append(dict(pair=key, mode=mode, subset=tag, measure=f, lo=lo, hi=hi,
                                        blocks=take.sum(), cells=area[take].sum(),
                                        rescued=comp["rescued"][take].sum(),
                                        mixed_cells=area[take & comp["mixed"]].sum(),
                                        wide_d_cells=area[take & (comp["range_px"] > 1)].sum()))


def factors(out, key, v, c):
    def summarize(values, by, group, select):
        if not select.any():
            return
        row = dict(pair=key, by=by, group=group, n=select.sum(), deep=(values["ez"][select] > 0).sum())
        for f in ("fine", "gross", "rescued", "both", "jump", "unknown", "smooth"):
            row[f] = values[f][select].sum()
        for f in FACTORS:
            quant(row, f, values[f][select])
            row["low_"+f] = values["low_"+f][select].sum()
        quant(row, "abs_z_m", abs(values["ez"][select]))
        quant(row, "abs_d_px", abs(values["ed"][select]))
        out["factors"].append(row)

    groups = {"all": np.ones_like(v["gross"])}
    groups.update({f: v[f] for f in ("fine", "gross", "rescued", "both")})
    for name, sel in groups.items():
        summarize(v, "all", name, sel)
        for layer in ("jump", "unknown", "smooth"):
            summarize(v, layer, name, sel & v[layer])
    sub = {k: data[v["gross"]] for k, data in v.items()}
    for lo, hi in SPANS + [(16, 40)]:
        take = (c["span"] >= lo) & (c["span"] <= hi)
        for what, mask in (("span", take), ("inside_span", take & c["inside"])):
            summarize(sub, what, f"{lo}-{hi}", mask)


def edges(a):
    vec = []
    for dim in (1, 2):
        sl = [slice(None)] * 3
        sl[dim] = slice(1, None)
        end = tuple(sl)
        sl[dim] = slice(None, -1)
        start = tuple(sl)
        g = a["gross"][start] & a["gross"][end]
        vec.append(dict(dd=abs(a["disp"][start][g]-a["disp"][end][g]),
                        flip=(a["ez"][start][g] > 0) != (a["ez"][end][g] > 0),
                        crossing=a["rescued"][start][g] != a["rescued"][end][g]))
    return pools(vec)


def edge_summary(out, key, data):
    dd = data["dd"]
    row = dict(pair=key, edges=len(dd), opposite=data["flip"].sum(), diff_photo=data["crossing"].sum(),
               d_gt1=(dd > 1).sum(), d_gt16=(dd > 16).sum())
    quant(row, "d_px", dd, (50, 90, 99, 100))
    out["edges"].append(row)


def clipping(a, cells):
    g = a["gross"]
    z, y, x = np.nonzero(g)
    v = dict(span=cells["span"], band=(y == 0) | (y == g.shape[1]-1),
             roi=(x == 0) | (x == g.shape[2]-1))
    for f in TAGS[2:]:
        v[f] = np.zeros(len(x), bool)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y+dy, x+dx
            valid = (yy >= 0) & (yy < g.shape[1]) & (xx >= 0) & (xx < g.shape[2])
            v[f][valid] |= a[f][z[valid], yy[valid], xx[valid]]
    for f in TAGS:
        need((~v[f] | cells[f]).all(), "edge " + f)
        v["block_"+f] = cells[f]
    v.update(any_edge=np.logical_or.reduce([v[f] for f in TAGS]), block_edge=~cells["inside"])
    return v


def clipping_summary(out, key, v):
    for lo, hi in [(1, 1504)] + SPANS:
        sel = (v["span"] >= lo) & (v["span"] <= hi)
        if sel.any():
            counts = {k: x[sel].sum() for k, x in v.items() if k != "span"}
            out["clipping"].append(dict(pair=key, lo=lo, hi=hi, n=sel.sum(), **counts))


def corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    dx, dy = x-x.mean(), y-y.mean()
    return np.sum(dx*dy) / np.sqrt(np.sum(dx**2)*np.sum(dy**2))


def demean(x, band):
    totals = np.bincount(band, weights=x)
    return x - totals[band] / np.bincount(band)[band]


def coefficients(row, fields, band):
    for k, (x, y) in fields.items():
        row[k+"_r"] = corr(x, y)
        row[k+"_within"] = corr(demean(x, band), demean(y, band))
        if k == "ez":
            row["diff_mm"] = 1000*np.sqrt(np.mean((x-y)**2))
            row["bias30_mm"], row["bias270_mm"] = 1000*x.mean(), 1000*y.mean()


def block_sum(x, dy, dx):
    n, h, w = x.shape
    rows, cols = (h-dy)//16, (w-dx)//16
    blocks = x[:, dy:dy+16*rows, dx:dx+16*cols].reshape(n, rows, 16, cols, 16)
    return blocks.sum((2, 4))


def lights(out, site, l, r):
    need(np.array_equal(l["q"], r["q"]), "same reference")
    common = l["all"] & r["all"]
    fine = l["fine"] & r["fine"]
    for a, b, key in ((l, r, "30"), (r, l, "270")):
        missing = a["all"] & ~b["all"]
        out["coverage"].append(dict(site=site, light=key, q=a["q"].sum(), n=a["all"].sum(),
                                    other_missing=missing.sum(), common=common.sum(),
                                    fine=a["fine"].sum(), fine_common=(a["fine"] & common).sum(),
                                    fine_both=fine.sum(), gross=a["gross"].sum(),
                                    gross_common=(a["gross"] & common).sum(),
                                    gross_other_missing=(a["gross"] & missing).sum()))
    for layer, valid in (("all", common), ("fine", fine)):
        for where, m in (("base", valid), ("smooth", valid & l["smooth"] & r["smooth"])):
            key = dict(site=site, layer=layer, region=where)
            g0, g1 = l["gross"][m], r["gross"][m]
            both = g0 & g1
            overlap = (g0 | g1).sum()
            row = dict(**key, cells=m.sum(), g30=g0.sum(), g270=g1.sum(), both=both.sum(),
                       union=overlap, iou=both.sum()/overlap if overlap else None,
                       same_sign=(both & ((l["ez"][m] > 0) == (r["ez"][m] > 0))).sum(),
                       both_d_close=(both & (abs(l["disp"][m]-r["disp"][m]) <= 1)).sum())
            types = ("ez", "ed", "gross")
            vals = {k: [a[k][m].astype(float) for a in (l, r)] for k in types}
            coefficients(row, vals, np.nonzero(m)[0])
            out["pixels"].append(row)
            for dy in (0, 8):
                for dx in (0, 8):
                    def total(field):
                        return block_sum(np.where(m, field, 0.), dy, dx)
                    counts = block_sum(m, dy, dx)
                    sums = {k: [total(a[k]) for a in (l, r)] for k in types}
                    if dx == dy == 0:
                        need(counts.sum() == m.sum() and sums["gross"][0].sum() == g0.sum()
                             and sums["gross"][1].sum() == g1.sum(), "tiling")
                    if layer == "all" and where == "base":
                        take = block_sum(fine, dy, dx) >= 128
                        need((counts[take] >= 128).all(), "nested")
                        fields = {k: [v[take]/counts[take] for v in sums[k]] for k in types}
                        sub = dict(site=site, dy=dy, dx=dx, blocks=take.sum(), cells=counts[take].sum(),
                                   g30=sums["gross"][0][take].sum(), g270=sums["gross"][1][take].sum())
                        coefficients(sub, fields, np.nonzero(take)[0])
                        out["fixed"].append(sub)
                    for limit in (1, 128, 256):
                        take = counts >= limit
                        if not take.any():
                            continue
                        fields = {k: [v[take]/counts[take] for v in sums[k]] for k in types}
                        g, h = (p > 0 for p in fields["gross"])
                        row = dict(**key, dy=dy, dx=dx, minimum=limit, blocks=take.sum(),
                                   cells=counts[take].sum(), g30=sums["gross"][0][take].sum(),
                                   g270=sums["gross"][1][take].sum(),
                                   blocks_any=(g | h).sum(), blocks_both=(g & h).sum())
                        coefficients(row, fields, np.nonzero(take)[0])
                        out["blocks"].append(row)


def tests():
    m = np.zeros((2, 5, 5), bool)
    m[0, 1, 1] = m[0, 2, 2] = m[0, 2, 3] = m[1, 1, 1] = True
    z = np.ones_like(m, float)
    z[0, 2, 3] = -1
    a = dict(gross=m, ez=z, disp=z, rescued=m)
    for key in TAGS[2:]:
        a[key] = np.zeros_like(m)
    a["no_scan"][0, 1, 2] = a["no_pred"][0, 3, 3] = True
    a["all"] = ~(a["no_scan"] | a["no_pred"])
    for mode, n in (("four", 3), ("eight", 2), ("signed", 4)):
        c, cells = components(a, mode)
        need(len(c["area"]) == n and c["inside"].sum() == 1 and c["area"].sum() == 4,
             "toy clipping")
        if mode == "four":
            need(cells["mixed"].sum() == 2 and cells["no_pred"].sum() == 2, "toy direction")
    v = np.arange(2*64*48).reshape(2, 64, 48)
    t = block_sum(v, 8, 8)
    need(t.shape == (2, 3, 2) and t[1, 2, 1] == v[1, 40:56, 24:40].sum(), "phase")
    need(corr(v, 1-v) == -1 and corr(v, 0*v) is None, "toy correlation")


def main(paths):
    tests()
    lock = locks()
    out = {k: [] for k in ("sizes", "bins", "edges", "factors", "coverage", "pixels", "blocks")}
    out.update(clipping=[], fixed=[])
    all_comp = {k: [] for k in ("four", "signed", "eight")}
    all_cells, all_v, all_edges, all_clip = [], [], [], []
    for site in "ABC":
        ref = reference(paths[0], site, lock[0])
        pair = []
        for light in (30, 270):
            key = f"{site}_{light}"
            a = pair_data(key, paths, lock, ref)
            pair.append(a)
            for mode in all_comp:
                c, cells = components(a, mode)
                sizes(out, key, mode, c)
                all_comp[mode].append(c)
                if mode == "four":
                    all_cells.append(cells)
            all_v.append(collect(a))
            all_edges.append(edges(a))
            all_clip.append(clipping(a, all_cells[-1]))
            clipping_summary(out, key, all_clip[-1])
            factors(out, key, all_v[-1], all_cells[-1])
            edge_summary(out, key, all_edges[-1])
        lights(out, site, *pair)
    for mode, comps in all_comp.items():
        sizes(out, "all", mode, pools(comps))
    v = pools(all_v)
    need(sum(r["q"] for r in out["coverage"]) == 1768892 and len(v["ez"]) == 1420202
         and v["gross"].sum() == 60121 and v["rescued"].sum() == 47126
         and v["both"].sum() == 12995 and v["fine"].sum() == 897069, "totals")
    factors(out, "all", v, pools(all_cells))
    edge_summary(out, "all", pools(all_edges))
    clipping_summary(out, "all", pools(all_clip))
    matches = [r for r in out["blocks"] if r["region"] == "base" and r["layer"] == "fine"
               and r["minimum"] == 128]
    for r, s in zip(matches, out["fixed"], strict=True):
        need(all(r[k] == s[k] for k in ("site", "dy", "dx", "blocks")), "fixed blocks")
    return out


def save(tables, write):
    for name, records in tables.items():
        p = HERE / (name + ".csv")
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})
        data = f.getvalue().encode("utf8")
        if write and not p.exists():
            with p.open("xb") as fp:
                fp.write(data)
        else:
            need(p.read_bytes() == data, "mismatch " + p.name)
        print(p.name, len(records), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs=3, help="E042 root, E044 predictions, E049 run")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    save(main(args.sources), args.write)
