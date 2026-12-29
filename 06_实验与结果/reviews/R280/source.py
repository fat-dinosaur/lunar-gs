"""R280: read only three frozen T11 sources and R278 label polygons."""
from pathlib import Path
from hashlib import sha256, file_digest
from types import SimpleNamespace
import csv
import json
import sys

import numpy as np
from scipy import ndimage as ndi


HERE = Path(__file__).resolve().parent
REV = HERE.parent
REC = REV.parent / "records"
sys.path.insert(0, str(REV / "R278"))
import terrain278 as t

SHAPE = (1216, 1936)
TOPS = tuple(range(80, 1100, 192))
PAIRS = [f"{a}_{b}" for a in "ABC" for b in (30, 270)]
LABEL = ("lower", "band", "other", "unresolved")
GEO = ("smooth", "jump", "unknown")
TOTAL = 1420202
ROI = np.zeros(SHAPE, bool)
ROI[32:1184, 400:1904] = True
STRIP = np.zeros_like(ROI)
for top in TOPS:
    STRIP[top+16:top+80, 400:1904] = True

PINS = {
    REC/"E042/scores.json": "a9bc5601198bfe880bdb2cda86b26abaf889b2d40ede3ac3e5af69605b72fcbd",
    REC/"E044/predictions.json": "61550e23fc28d2f041b25bf163895507079fd8f7cd8c93af5b8bbdce973e7350",
    REC/"E049/predictions.json": "ec6bb243e41a6ee0e411427fba47f306f3708c1891e9b525d8d9db2936edd71e",
    REV/"R258/coverage.csv": "f71634a8a594d1c465e2671cc981dbbf7ca2b22d98babdf0cc746563887fcfb7",
    REV/"R261/blocks.csv": "6351f8b840d70ea4da047c8d038d6f52425aca39ed56e73899ba5a500fb19427",
    REV/"R267/groups.csv": "0ad687665c141394004635c135552f2f2b4894587037cbc7b77df2db8cccf2e3",
    REV/"R278/terrain278.py": "69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f",
    REV/"R278/reader1.json": "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
    REV/"R278/reader2.json": "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def locks():
    for p, h in PINS.items():
        need(sha256(p.read_bytes()).hexdigest() == h, "public input "+p.name)
    need(Path(t.__file__).resolve() == REV/"R278/terrain278.py", "annotation module")
    coverage = {r["site"]+"_"+r["light"]:r for r in csv_rows(REV/"R258/coverage.csv")}
    return SimpleNamespace(scan=json.loads((REC/"E042/scores.json").read_bytes()),
                           views=json.loads((REC/"E044/predictions.json").read_bytes())["views"],
                           blocks=json.loads((REC/"E049/predictions.json").read_bytes())["blocks"],
                           coverage=coverage)


def archive(path, signature):
    need(path.is_file() and path.resolve() == path, "file "+path.name)
    with path.open("rb") as f:
        need(file_digest(f, "sha256").hexdigest() == signature, "digest "+path.name)
    return np.load(path, allow_pickle=False)


def frame(site, paths, lock):
    need(site in ("A", "B", "C"), "station")
    stamp = lock.scan[site]
    with archive(paths.polar/"eval"/(site+".npz"), stamp["reference_sha256"]) as f:
        q, z, d = f["q"], f["depth_m"].astype(float), f["disparity_px"].astype(float)
    need(q.shape == SHAPE == z.shape == d.shape and q.dtype == bool and
         q.sum() == stamp["q"] and not (q & ~ROI).any() and (z[q] > 0).all() and
         np.isfinite(z[q]).all() and (d[q] > 0).all(), "reference")
    regions = t.masks(site)
    labels = np.zeros(SHAPE, np.uint8)
    for i, key in enumerate(LABEL, 1):
        need(not labels[regions[key]].any(), "partition")
        labels[regions[key]] = i
    need(labels.min() > 0, "label gaps")
    del regions
    # Neighbourhoods refer to full image addresses. Q is empty at the frame boundary.
    full, jump = q.copy(), np.zeros_like(q)
    for axis in (0, 1):
        for move in (-1, 1):
            near = np.roll(q, move, axis=axis)
            full &= near
            jump |= q & near & (np.abs(z-np.roll(z, move, axis=axis)) > .25)
    geom = np.where(jump, 1, np.where(full, 0, 2)).astype(np.uint8)
    core = ndi.minimum_filter(q & (labels == 1), 11, mode="constant")
    core &= ndi.maximum_filter(np.where(q, d, -np.inf), 11) <= d+1.
    core &= ndi.minimum_filter(np.where(q, d, np.inf), 11) >= d-1.
    return SimpleNamespace(q=q, z=z, d=d, labels=labels, geom=geom, core=core)


def images(pair, paths, lock, ref):
    need(pair in PAIRS, "photo ID")
    with archive(paths.polar/"run/inputs"/(pair+".npz"), lock.views[pair]["input_sha256"]) as f:
        left, right, vl, vr = (f[k] for k in ("left", "right", "valid_left", "valid_right"))
        fb = float(f["K"][0, 0])*float(f["baseline_m"].item())
        need(np.array_equal(f["roi"], ROI), "ROI")
    need(left.shape == right.shape == vl.shape == vr.shape == SHAPE and
         vl.dtype == vr.dtype == bool and left.dtype == right.dtype == np.uint16 and
         max(left.max(), right.max()) <= 4095 and vl[ref.q].all(), "image format")
    need(np.allclose(ref.d[ref.q]*ref.z[ref.q], fb, rtol=1e-12, atol=0), "Q units")
    return SimpleNamespace(left=np.sqrt(left/4095.), right=np.sqrt(right/4095.),
                           vl=vl, vr=vr, fb=fb)


def predictions(pair, paths, lock, im, ref):
    need(pair in PAIRS, "prediction ID")
    view = lock.views[pair]
    arrays = []
    for method, root, field in (("sgbm", paths.polar/"run/predictions", "sgbm_sha256"),
                                ("photo", paths.photo, "prediction_sha256")):
        with archive(root/(pair+".npz"), view[field]) as f:
            d = f["disparity_px"]
            z = f["depth_m"]
            if method == "photo" and pair == "B_270":
                extra = {s:f[s] for s in ("anchor", "radius_px", "protected", "fallback")}
        live = np.isfinite(d)
        need(d.shape == SHAPE and np.array_equal(live, np.isfinite(z)) and im.vl[live].all()
             and (d[live] > 0).all() and int((live & ROI).sum()) == view["predicted_roi"]
             and np.allclose(d[live].astype(float)*z[live], im.fb, rtol=2e-7, atol=0), "prediction")
        if method == "sgbm":
            first = live
            gross = np.zeros(SHAPE, bool)
        else:
            need(np.array_equal(live, first), "inconsistent support")
        for y in TOPS:
            name = f"{pair}_{method}_{y}"
            info = lock.blocks[name]
            sl = slice(y, y+96)
            with archive(paths.init/name/"init.npz", info["files"]["init.npz"]) as f:
                m = f["mask"].astype(bool)
                start = f["start"]
                raw = f["raw"].astype(float)
                need(np.array_equal(live[sl], m) and m.sum() == info["kernels"] and
                     np.array_equal(start, d[sl][m].astype(np.float32)), name+" identity")
                keep = (STRIP[sl] & ref.q[sl])[m]
                need(np.allclose(start[keep]*raw[keep], im.fb, rtol=2e-7, atol=0), name+" units")
                large = abs(raw[keep]-ref.z[sl][m][keep]) > 1.
                need(np.array_equal(large, abs(z[sl][m][keep].astype(float)-ref.z[sl][m][keep]) > 1.),
                     name+" rounding")
                if method == "sgbm":
                    gross[sl][m & STRIP[sl] & ref.q[sl]] = large
        arrays.append(d)
    main = STRIP & ref.q & first
    published = lock.coverage[pair]
    need([int((STRIP & ref.q).sum()), int(main.sum()), int(gross.sum())] ==
         [int(published[k]) for k in ("q", "n", "gross")], pair+" R258")
    regions = disputed(gross, arrays[0], extra, ref.q) if pair == "B_270" else {}
    return SimpleNamespace(s=arrays[0], p=arrays[1], live=first, main=main, regions=regions)


def disputed(gross, s, extra, q):
    box = csv_rows(REV/"R261/blocks.csv")[3]
    need(box["pair"] == "B_270" and int(box["first_row"]) == 288, "block number")
    part, _ = ndi.label(gross[288:352, 400:1904])
    chosen = np.zeros_like(q)
    for i, (v, u) in enumerate(ndi.find_objects(part), 1):
        if (400+u.start, 399+u.stop, 288+v.start, 287+v.stop) == tuple(
                int(box[k]) for k in ("xmin", "xmax", "ymin", "ymax")):
            if np.sum(part[v, u] == i) == int(box["n"]):
                chosen[288:352, 400:1904] |= part == i
    anchor = extra["anchor"]
    need(chosen.sum() == 1407 and (extra["radius_px"][chosen] == 324).all() and
         not ((anchor | extra["protected"] | extra["fallback"]) & chosen).any(), "B_270 component")
    union = ndi.maximum_filter(chosen, size=649, mode="constant") & anchor
    # E044 clips each seed update to .75 px; the gap makes the high-set identity exact.
    need(np.min(abs(s[union]-256.)) > .75, "ambiguous seed class")
    high = union & (s >= 256)
    x, y = np.nonzero(chosen)[::-1]
    a, b = np.nonzero(high)[::-1]
    need(max(x.max()-a.min(), a.max()-x.min(), y.max()-b.min(), b.max()-y.min()) <= 324,
         "all high supports used")
    need((union.sum(), (union & q).sum(), high.sum(), (high & q).sum()) ==
         (37179, 11505, 1983, 75), "R267 supports")
    return {"block":chosen, "anchors":union, "high":high}
