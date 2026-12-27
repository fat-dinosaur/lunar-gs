"""Only A. No labels or generator objects enter the numerical inverse."""
import os
from pathlib import Path
import sys
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
from collections import defaultdict
from hashlib import sha256
from itertools import product
import argparse
import csv
import math
import time
import numpy as np
from pit_forward import simulate_a, truth
from unknown_law import estimate, prepare, layout
from unknown_law.controls import suite

WORLD = ("P", "M", "F")
LAWS = ("lambert", "ls", "mix")
GAINS = (1., .8, 1.25)
METHODS = ("geom", "known", "wrong", "endpoint", "profile", "known_unit", "wrong_unit", "profile_unit")


def digest(*xs):
    h = sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
    return h.hexdigest()


def compile_grid(pair):
    assert pair.epoch == "A"
    s = pair.shape
    return layout(width_m=s.w, center_m=(s.cx, s.cy),
                  projectors=tuple(v.local for v in pair.views))


def vectors(pair):
    return tuple(np.stack([getattr(v, field) for v in pair.views]) for field in ("sun", "view"))


def mixed(clean_l, clean_s, sun, obs, world):
    """Outside estimator: exactly integrate arithmetic-mixture illumination and M material."""
    if world in ("P", "F"):
        return .5*(clean_l+clean_s)
    assert world == "M"
    lam = sun[:, 2]
    ls = lam/(lam+obs[:, 2])
    hybrid = .5*(lam+ls)
    a = clean_l*(lam[0]/lam)[:, None, None]
    b = clean_s*(ls[0]/ls)[:, None, None]
    return .5*(a+b)*(hybrid/hybrid[0])[:, None, None]


def generate(g, rotate, world, anchor):
    # This layer alone builds the paired development controls. All exposures are pre-noise.
    draws = {(law, s): simulate_a(g, world, law=law, rotate=rotate, noise=s, sub=2)
             for law, s in product(LAWS[:2], (0., .002))}
    first = draws["lambert", 0.]
    sun, obs = vectors(first)
    for pair in draws.values():
        assert pair.epoch == "A" and pair.shape == anchor.shape
        for v, a in zip(pair.views, anchor.views, strict=True):
            assert (v.pid, v.sample0, v.line0, v.rotation_deg) == (a.pid, a.sample0, a.line0, 0.)
        assert all(np.array_equal(x, y) for x, y in zip(vectors(pair), (sun, obs), strict=True))
    clean = {law: draws[law, 0.].images for law in LAWS[:2]}
    clean["mix"] = mixed(clean["lambert"], clean["ls"], sun, obs, world)
    noise = draws["lambert", .002].images-clean["lambert"]
    np.testing.assert_allclose(noise, draws["ls", .002].images-clean["ls"], atol=2.e-16, rtol=0.)
    for law, sigma, gain in product(LAWS, (0., .002), GAINS):
        if gain == 1. and law in LAWS[:2]:
            image = draws[law, sigma].images
        else:
            image = clean[law].copy()
            image[1] *= gain
            if sigma:
                image += noise
        image.flags.writeable = False
        yield law, sigma, gain, image, sun, obs


def infer():
    records = []
    for g in range(8):
        anchor = simulate_a(g, "F")
        grid = compile_grid(anchor)
        for rotate, world in product((False, True), WORLD):
            geometry = None
            for law, sigma, gain, image, sun, obs in generate(g, rotate, world, anchor):
                if geometry is None:
                    geometry = prepare(grid, suns=sun, observers=obs)
                    geom_sha = digest(grid.rc, grid.slopes, sun, obs)
                estimates, curves, key = suite(image, geometry)
                if not records:
                    assert estimates["profile"] == estimate(image, geometry)
                item = dict(group=g, law=law, rotated=int(rotate), noise=sigma, world=world,
                            gain=gain, image_sha=digest(image), geometry_sha=geom_sha,
                            profile_sha=digest(curves["profile"]), endpoint_law=key)
                records.append((item, estimates))
        print("A-only predictions", g, len(records), flush=True)
    assert len(records) == 864
    return records


def assess(records):
    # No depth label or law mapping is needed until all predictions are frozen in memory.
    with (ROOT/"06_实验与结果/records/E029/A.csv").open(encoding="utf-8-sig", newline="") as f:
        archived = {(int(r["group"]), r["law"], int(r["rotate"]), float(r["noise"]), r["world"]):
                    r["image_sha"] for r in csv.DictReader(f)
                    if r["method"] == "zero" and r["variant"] == "base"}
    assert len(archived) == 192
    rows = []
    checked = set()
    for item, estimates in records:
        label = item["law"]
        if item["gain"] == 1. and label != "mix":
            key = tuple(item[k] for k in ("group", "law", "rotated", "noise", "world"))
            assert archived[key] == item["image_sha"]
            checked.add(key)
        actual = truth(item["group"], item["world"]).depth
        wrong = "ls" if label == "lambert" else "lambert"
        p = estimates["profile"]
        row = dict(item, truth_m=actual, exponent=p.exponent, inferred_gain=p.gain_ratio,
                   axis_sd=p.axis_sd, gap_half_m=p.separation)
        for method in METHODS:
            k = method.replace("known", label).replace("wrong", wrong)
            est = estimates[k]
            row[method+"_m"] = est.depth_m
            row[method+"_ae"] = abs(est.depth_m-actual)
            row[method+"_grid"] = est.index
            row[method+"_loss"] = est.mse
        rows.append(row)
    assert checked == set(archived)
    print("original A image digests", len(checked))
    return rows


def summarize(rows):
    blocks = defaultdict(list)
    for r in rows:
        g, law, rot, noise, gain, w = (r[k] for k in ("group", "law", "rotated", "noise", "gain", "world"))
        family = "new" if law == "mix" else "original"
        blocks[family, gain, w, "all", "-", "-", "-"].append(r)
        blocks[family, gain, w, "condition", law, rot, noise].append(r)
        if gain == 1.:
            blocks[family, gain, w, "group", g, "-", "-"].append(r)
    for (family, gain, w, layer, label, rot, noise), sub in blocks.items():
        means = {m: np.mean([r[m+"_ae"] for r in sub]) for m in METHODS}
        yield dict(family=family, gain=gain, world=w, layer=layer, law_or_group=label,
                   rotated=rot, noise=noise, n=len(sub), **means,
                   max_profile=max(r["profile_ae"] for r in sub),
                   edges=sum(r["profile_grid"] in (0, 32) for r in sub),
                   undefined=sum(r["exponent"] is None for r in sub),
                   lower_loss_worse_depth=sum(r["profile_loss"] < r["known_loss"]-1.e-14 and
                                              r["profile_ae"] > r["known_ae"]+1.e-10 for r in sub))


def report(path, rows, write):
    if write:
        with path.open("x", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open(encoding="ascii", newline="") as f:
            for i, (a, b) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
                assert list(a) == list(b)
                for k, val in b.items():
                    if isinstance(val, (float, np.floating)):
                        assert math.isclose(float(a[k]), val, abs_tol=1.e-10, rel_tol=1.e-9), (i, k)
                    else:
                        assert a[k] == ("" if val is None else str(val)), (i, k)
    print(path.name, len(rows), "new" if write else "matched")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    scores = assess(infer())
    summary = list(summarize(scores))
    for r in summary:
        if r["layer"] == "all":
            print(r["family"], r["gain"], r["world"],
                  " ".join("%s=%.5f"%(m,r[m]) for m in METHODS))
    report(HERE/"predictions.csv", scores, args.record)
    report(HERE/"summary.csv", summary, args.record)
    print("seconds", round(time.perf_counter()-start, 3))
    if sys.platform == "win32":
        # Peak resident working set, this one worker, including the camera and imports.
        import ctypes as ct
        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("rest", ct.c_size_t*7)]
        mem = Counters()
        mem.size = ct.sizeof(mem)
        ok = ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(mem), mem.size)
        assert ok and 0 < mem.peak < 1_000_000_000
        print("peak working set MiB", round(mem.peak/2**20, 2))
