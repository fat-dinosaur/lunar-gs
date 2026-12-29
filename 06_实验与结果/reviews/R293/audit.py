"""R293 offline T11 diagnosis. No image, Q or per-centre output."""
import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter

from fit import summarize
from geometry import tangent, chords

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"R280"))
import source

need = source.need
PINS = {HERE.parent/"R280/source.py": "d624b2bcaa9ef9e575c44b5078dbc673252e3d97b294a5506e6853487a017e92",
        source.REC/"E042/predictions.json": "9f772fe01dcba22b5c5acb1c9a2229905c0a6177a1e7101d817e24ec07b7df0a",
        HERE/"PLAN.md": "fb3edac046f21156e465af3999adc4aa8a53cd4f9eb53eb2a375061ca8f7e912",
        HERE/"check/a.csv": "f54a39cd82cbb8a6f3df1ab8d0884daF69c0e0058034e22a98778280c9f39115".lower()}
SPANS = (4, 16)
NAMES = ("support", "quality", "scale", "bands", "folds", "scores", "moments")


def texture(dn, valid, y, x):
    """Minimum contrast in the two 11x11 source windows, as in R280's left test."""
    cover = minimum_filter(valid, size=11, mode="constant")[y, x]
    z = np.sqrt(dn/4095.)
    m = uniform_filter(z, 11)[y, x]
    v = uniform_filter(z*z, 11)[y, x]-m*m
    return cover, v < (2./255)**2


def observations(base, site, lock):
    controls = json.loads((source.REC/"E042/predictions.json").read_bytes())
    k = np.asarray(controls["K"])
    need(site in ("A", "B", "C") and k[0, 1] == k[1, 0] == 0 and
         np.array_equal(k[2], [0., 0., 1.]), "site and camera")
    ref = source.frame(site, SimpleNamespace(polar=base), lock)
    y, x = np.nonzero(source.STRIP & ref.q)
    live = np.ones(len(y), bool)
    weak = np.zeros_like(live)
    complete = live.copy()
    lamps = []
    for lamp in ("30", "270"):
        key = site+"_"+lamp
        info = controls["views"][key]
        old = lock.coverage[key]
        need(info["prediction_sha256"] == lock.views[key]["sgbm_sha256"] and
             info["input_sha256"] == lock.views[key]["input_sha256"], "E042 and E044 identity")
        with source.archive(base/"run/inputs"/(key+".npz"), info["input_sha256"]) as f:
            dn, vl = f["left"], f["valid_left"]
            need(dn.shape == vl.shape == source.SHAPE and dn.dtype == np.uint16 and
                 vl.dtype == bool and dn.max() <= 4095 and np.array_equal(k, f["K"]) and
                 np.array_equal(f["roi"], source.ROI), "format")
            need(np.allclose(ref.d[y, x]*ref.z[y, x], k[0, 0]*float(f["baseline_m"].item()),
                             rtol=1e-12, atol=0.), "Q depth")
        with source.archive(base/"run/predictions"/(key+".npz"), info["prediction_sha256"]) as f:
            ok = np.isfinite(f["disparity_px"][y, x])
            need(len(y) == int(old["q"]) and ok.sum() == int(old["n"]), "E049 strip identity")
            live &= ok
        cover, flat = texture(dn, vl, y, x)
        complete &= cover
        weak |= flat
        lamps.append((dn, vl))
    need(live.sum() == int(old["common"]), "old common")
    # For the lag, wrap within the same 1504-column scoring domain.
    a, av = lamps[0]
    b, bv = lamps[1]
    addresses = [(y, x-1), (y, x+1), (y-1, x), (y+1, x), (y, 400+(x-400+128) % 1504)]
    variants = np.stack([b[j, i] for j, i in addresses], axis=1)
    varok = np.stack([bv[j, i] for j, i in addresses], axis=1) & (variants >= 16) & (variants <= 4094)
    return SimpleNamespace(k=k, ref=ref, y=y, x=x, band=(y-96)//192, live=live,
                           weak=weak, complete=complete, a=a[y, x], b=b[y, x],
                           lit=av[y, x] & bv[y, x], shifted=variants, shiftok=varok)


def photometry(out, site, v):
    labels = v.ref.labels[v.y, v.x]
    for group, zone in (("q", np.ones(len(labels), bool)), ("both_s", v.live),
                        ("lower_both_s", v.live & (labels == 1))):
        a, b = v.a[zone], v.b[zone]
        out["quality"].append(dict(site=site, group=group, n=int(zone.sum()),
            t=int((labels[zone] == 1).sum()), band=int((labels[zone] == 2).sum()),
            other=int((labels[zone] == 3).sum()), unresolved=int((labels[zone] == 4).sum()),
            invalid=int((~v.lit[zone]).sum()), zero=int(((a == 0) | (b == 0)).sum()),
            dim=int((((a >= 1) & (a < 16)) | ((b >= 1) & (b < 16))).sum()),
            saturation=int(((a >= 4095) | (b >= 4095)).sum()),
            min_lt128=int((np.minimum(a, b) < 128).sum()),
            window_missing=int((~v.complete[zone]).sum()),
            weak=int((v.complete & v.weak & zone).sum())))


def metric(row, tag, arr):
    if len(arr):
        row[tag+"_median"], row[tag+"_p90"] = np.quantile(arr, [.5, .9])


def targets(out, site, v, span):
    ref, x, y = v.ref, v.x, v.y
    h = span//2
    ends = [(y, x-h), (y, x+h), (y-h, x), (y+h, x)]
    z = ref.z[y, x]
    z4 = np.array([ref.z[w] for w in ends])
    has_q = np.logical_and.reduce([ref.q[w] for w in ends])
    lower = ref.labels[y, x] == 1
    sem = np.logical_and.reduce([ref.labels[w] == 1 for w in ends])
    near = ref.geom[y, x]
    small = np.max(np.abs(z4-z), axis=0) <= .25
    lo = np.minimum(v.a, v.b)
    safe = v.lit & (np.maximum(v.a, v.b) <= 4094)
    dn = safe & (lo >= 16)
    r, f = chords(x, y, z4, v.k, span)
    pq, front, stable = tangent(r, f)
    support = dict(site=site, span=span, strips=int(source.STRIP.sum()), q=len(x))
    keep = np.ones(len(x), bool)
    for name, mask in (("both_s", v.live), ("lower", lower), ("valid", v.lit),
                       ("dn", dn), ("end_q", has_q), ("end_lower", sem), ("no_jump", near != 1),
                       ("no_step", small), ("front", front), ("main", stable)):
        keep &= mask
        support[name] = int(keep.sum())
    support.update(missing_neighbor=int((keep & (near == 2)).sum()),
                   weak=int((keep & v.complete & v.weak).sum()),
                   strong=int((keep & v.complete & ~v.weak).sum()))
    out["support"].append(support)
    geom = has_q & (near != 1) & small & stable
    semantic = geom & lower & sem
    need(np.array_equal(keep, semantic & v.live & dn), "support")
    common = semantic & v.live & safe
    scopes = dict(main=keep, no_s=semantic & dn, bright=common & (lo >= 128),
                  positive=common & (lo >= 1), weak=keep & v.complete & v.weak,
                  strong=keep & v.complete & ~v.weak, full4=keep & (near == 0),
                  any_label=geom & v.live & dn)
    # Only perturb the four depth readings. Do not update the original support.
    row = dict(site=site, span=span, n=int(keep.sum()))
    for label, chord in (("h_mm", r), ("v_mm", f)):
        metric(row, label, np.linalg.norm(chord[keep], axis=1)*1000.)
    rounded = np.floor(z4[:, keep]*1000.+.5)*.001
    changed, ok, stable2 = tangent(*chords(x[keep], y[keep], rounded, v.k, span))
    row.update(rounded_nonfront=int((~ok).sum()), rounded_outside=int((ok & ~stable2).sum()))
    metric(row, "round_change", np.linalg.norm(pq[keep][ok]-changed[ok], axis=1))
    out["scale"].append(row)
    return pq, scopes


def station(out, site, base, lock):
    v = observations(base, site, lock)
    photometry(out, site, v)
    surface = {span:targets(out, site, v, span) for span in SPANS}
    both = surface[4][1]["main"] & surface[16][1]["main"]
    row = dict(site=site, span="both", n=int(both.sum()))
    metric(row, "span_change", np.linalg.norm(surface[4][0][both]-surface[16][0][both], axis=1))
    out["scale"].append(row)
    # Zero is masked in every analysis. Clamping here only keeps the unused array slots finite.
    def log(dn):
        return np.log(np.maximum(1., dn.astype(float)))
    for span, (pq, scopes) in surface.items():
        data = np.column_stack([np.ones(len(v.x)), (v.x-1152)/752., (v.y-608)/576.,
                                log(v.a), log(v.b), pq])
        for group, mask in dict(**scopes, common=both).items():
            summarize(out, dict(site=site, span=span, group=group), data, v.band, mask)
        for group, sl in (("jitter", slice(0, 4)), ("lag", slice(4, 5))):
            mask = scopes["main"] & v.shiftok[:, sl].all(axis=1)
            shifted = np.column_stack([data, log(v.shifted[:, sl])])
            summarize(out, dict(site=site, span=span, group=group), shifted, v.band, mask)


def independent(rows):
    keys = {(int(r["span"]), int(r["fold"]), r["model"]):r for r in rows if r["site"] == "A"}
    cross = source.csv_rows(HERE/"check/a.csv")
    worst = 0.
    seen = set()
    for target in cross:
        key = (int(target["span"]), int(target["fold"]), target["model"])
        seen.add(key)
        actual = keys[key]
        for col in ("train", "test"):
            need(int(actual[col]) == int(target[col]), (key, col))
        for col in ("sse_p", "sse_q"):
            if not target[col]:
                need(actual["status"] == "small", "absent")
            else:
                x, y = float(actual[col]), float(target[col])
                need(abs(x-y) <= max(1., abs(y))*1.e-8, (key, col, x, y))
                worst = max(worst, abs(x-y))
    need(len(seen) == len(cross) == 48, "independent A coverage")
    print("independent A 48 rows, max absolute SSE difference", worst)


def encode(rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v, ".17g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return f.getvalue().encode()


def run(base, write):
    start = time.monotonic()
    for path, digest in PINS.items():
        need(sha256(path.read_bytes()).hexdigest() == digest, path.name)
    need(Path(source.__file__).resolve() == HERE.parent/"R280/source.py", "source")
    lock = source.locks()
    out = {name:[] for name in NAMES}
    for site in "ABC":
        station(out, site, base, lock)
        print(site, "seconds", round(time.monotonic()-start, 2), flush=True)
        if site == "A":
            independent(out["folds"])
    for name, rows in out.items():
        data = encode(rows)
        path = HERE/(name+".csv")
        if write and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        need(path.read_bytes() == data, name+" differs")
        print(name, len(rows), sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("polar", type=lambda s:Path(os.path.abspath(s)))
    parser.add_argument("--write", action="store_true", help="create missing aggregated tables only")
    args = parser.parse_args()
    run(args.polar, args.write)
