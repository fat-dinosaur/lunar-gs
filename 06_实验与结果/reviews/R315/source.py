"""R315. Stream T11 summaries only. All arrays and coordinates stay local."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RULE = HERE.parent / "R278"
sys.path.insert(0, str(RULE))
import terrain278  # noqa: E402

TOP = (80, 272, 464, 656, 848, 1040)
LIGHTS = ("30", "270")
SITES = "ABC"
FB = 625.3173359402946
SHAPE = (1216, 1936)
DOMAINS = ("TT", "all", "TP")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def write_table(out, name, rows):
    path = out / (name + ".csv")
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            require(set(row) == set(keys), name)
            writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating))
                             else v for k, v in row.items()})


def load_json(path):
    return json.loads(path.read_text("utf8"))


def check(arr, size):
    require(arr.shape == size, "geometry")
    require((np.isnan(arr) | (np.isfinite(arr) & (arr > 0))).all(), "depth/disparity")


def read(run, polar, tables):
    def sign(path, root, expected=None):
        with path.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        if expected is not None:
            require(h == expected, path.name)
        tables["sources"].append(dict(file=root + "/" + path.name, sha256=h))

    for root, base, files in (
        ("e59", run, ("settings.json", "predictions.json")),
        ("eval", polar / "eval", ("scores.json",)),
        ("sgbm", polar / "run", ("predictions.json",)),
        ("R278", RULE, ("reader1.json", "reader2.json", "terrain278.py")),
    ):
        for name in files:
            sign(base / name, root)
    pred = load_json(run / "predictions.json")
    settings = pred["settings"]
    require(settings == load_json(run / "settings.json") and
            settings["tops"] == list(TOP), "settings")
    proto = "06_实验与结果/protocols/E059_同位互补.md"
    # Git checkout on Windows can expand LF to CRLF. Sign the frozen LF text.
    h = hashlib.sha256((HERE.parents[2] / proto).read_text("utf8").encode()).hexdigest()
    require(h == settings["code"][proto], "protocol")
    tables["sources"].append(dict(file=proto, sha256=h))
    ev = load_json(polar / "eval" / "scores.json")
    base = load_json(polar / "run" / "predictions.json")
    require(base["K"][0][0] * base["baseline_m"] == FB, "fb")
    for s in SITES:
        station = pred["stations"][s]
        sign(run / (s + ".json"), "e59")
        require(load_json(run / (s + ".json")) == station and
                station["fb"] == FB and station["station"] == s, "station")
        path = polar / "eval" / (s + ".npz")
        sign(path, "eval", ev[s]["reference_sha256"])
        with np.load(path, allow_pickle=False) as f:
            q, z, d = (f[k] for k in ("q", "depth_m", "disparity_px"))
        require(q.shape == z.shape == d.shape == SHAPE and q.dtype == bool and
                q.sum() == ev[s]["q"], "reference Q")
        terrain = terrain278.masks(s)
        lower, upper = terrain["lower"], terrain["upper"]
        del terrain
        original = []
        for light in LIGHTS:
            key = s + "_" + light
            path = polar / "run" / "predictions" / (key + ".npz")
            sign(path, "predictions", base["views"][key]["prediction_sha256"])
            with np.load(path, allow_pickle=False) as f:
                original.append((f["disparity_px"], f["depth_m"]))
        for top in TOP:
            name = f"{s}_{top}.npz"
            sign(run / name, "e59", station["files"][name])
            with np.load(run / name, allow_pickle=False) as f:
                a = {k: f[k] for k in ("d0", "d1", "p0", "p1", "M", "H", "F")}
            size = (64, SHAPE[1])
            for v in a.values():
                check(v, size)
            sl = slice(top+16, top+80)
            qa, za, da = q[sl], z[sl], d[sl]
            require((za[qa] > 0).all() and np.array_equal(FB / za[qa], da[qa])
                    and np.isfinite(da[qa]).all(), "reference conversion")
            finite = [np.isfinite(a["d"+str(t)]) for t in (0, 1)]
            both = finite[0] & finite[1]
            union = finite[0] | finite[1]
            for key in ("M", "F", "H"):
                require(np.isfinite(a[key][union]).all(), "lost union " + key)
            for t, valid in enumerate(finite):
                raw = original[t][0][sl]
                depth = original[t][1][sl].astype(np.float64)
                cur, pc = a[f"d{t}"], a[f"p{t}"]
                require(np.array_equal(cur, raw, equal_nan=True), "strip alignment")
                require(np.array_equal(valid, np.isfinite(pc)) and
                        np.array_equal(valid, np.isfinite(depth)), "missing PC or depth")
                one = valid & ~both
                require(np.array_equal(a["M"][one], pc[one]), "single PC")
                mask = qa & valid
                j = np.abs(depth[mask]-za[mask])
                k = np.abs(FB/cur[mask]-za[mask])
                tables["strips"].append(dict(
                    station=s, light=LIGHTS[t], top=top, row0=top+16,
                    n_d=int(valid.sum()), n_qd=int(mask.sum()),
                    f32_vs_fb_max_mm=1000*np.max(abs(depth[mask]-FB/cur[mask]), initial=0.),
                    coarse_switch=int(((j > 1) != (k > 1)).sum()),
                    fine_switch=int((((j <= 1) != (k <= 1)) &
                                     (abs(cur[mask]-da[mask]) <= 1)).sum())))
            for domain, land in (("TT", lower[sl]), ("all", True), ("TP", upper[sl])):
                keep = qa & land
                ii = keep & union
                tables["coverage"].append(dict(
                    domain=domain, station=s, top=top, q=int(keep.sum()),
                    both=int((keep & both).sum()), union=int(ii.sum()),
                    only30=int((ii & ~finite[1]).sum()), only270=int((ii & ~finite[0]).sum()),
                    neither=int((keep & ~union).sum()),
                    h_extra=int((keep & ~union & np.isfinite(a["H"])).sum())))
                y, x = np.nonzero(ii)
                yield domain, s, dict(x=x, y=y+sl.start, z=za[ii], ref=da[ii],
                                      **{k: v[ii] for k, v in a.items()})
        del original, q, z, d, lower, upper
