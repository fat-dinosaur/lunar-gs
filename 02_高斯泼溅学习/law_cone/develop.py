"""Deterministic, single-process A-only E030 development. No other image sources."""
import os
for _env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[_env] = "1"
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
import argparse
import csv
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from unknown_law.develop import (np, digest, report, compile_grid, generate, vectors,
                                 simulate_a, truth, WORLD, LAWS)
from unknown_law import ratios, finish, solve as previous
from pit_forward.model import Truth, texture, reflectance, _noise
from pit_forward.geometry import _beam, _hit
from law_cone import solve, prepare, layout, _predict, _measure, _vectors

METHODS = ("zero", "geom", "endpoint", "profile", "dense", "log", "aperture", "raw", "main")


def custom(g, anchor, sun, obs, d):
    """Only the outer generator uses depth. Synthetic group and A noise streams unchanged."""
    signal = {k: [] for k in LAWS[:2]}
    for j in range(2):
        p = _hit(_beam("A", j, 2), 0., Truth(d, anchor.shape))
        if d:
            base = .4*texture(g, p.x, p.y)
        else:
            base = .4*(1.+.1*np.sin(2.*np.pi*p.x))
        for law in signal:
            r = reflectance(p.zx, p.zy, sun[j], obs[j], law)
            assert np.min(r) > 0.
            signal[law].append((base*r).mean(axis=(-1, -2)))
    clean = {law: np.stack(vals) for law, vals in signal.items()}
    if d == 0.:
        yield "lambert", 0., clean["lambert"]
        return
    clean["mix"] = .5*(clean["lambert"]+clean["ls"])
    noise = np.stack([_noise(g, "A", j, 96) for j in range(2)])
    for law, sigma in product(LAWS, (0., .002)):
        yield law, sigma, clean[law]+sigma*noise


def controls(images, geo):
    """Every scenario uses all methods. No world, law or development key here."""
    y = ratios(images, geo)
    geom, _ = finish(y, geo)
    p, p_loss = previous(y, geo)
    l = y-geo.lambert
    e0, _ = finish(l, geo)
    e1, _ = finish(l-geo.law_axis, geo)
    endpoint = min((e0, e1), key=lambda e: e.mse)
    dense = _predict(*_vectors(y, geo, smooth=False))
    log = _predict(*_vectors(_measure(images, geo, compensate=False), geo, smooth=False))
    aperture = _predict(*_vectors(_measure(images, geo), geo, smooth=False))
    return dict(zero_m=0., geom_m=geom.depth_m, endpoint_m=endpoint.depth_m, profile_m=p.depth_m,
                dense_m=dense.raw_m, log_m=log.raw_m, aperture_m=aperture.raw_m,
                profile_grid_gain=float(max(0., p_loss[8]-p_loss.min())))


def infer():
    rows = []
    timings = defaultdict(list)
    for group in range(8):
        anchor = simulate_a(group, "F")
        s = anchor.shape
        assert anchor.epoch == "A"
        maps = {}
        for kind, w, cx in (("base", s.w, s.cx), ("offset", s.w, s.cx+.5),
                             ("width", 1.1*s.w, s.cx)):
            t = perf_counter()
            maps[kind] = layout(width_m=w, center_m=(cx, s.cy),
                                projectors=tuple(v.local for v in anchor.views))
            timings["layout"].append(perf_counter()-t)
        for rotate in (False, True):
            sun, obs = vectors(simulate_a(group, "F", rotate=rotate))
            geos = {}
            hashes = {}
            for kind, grid in maps.items():
                t = perf_counter()
                geos[kind] = prepare(grid, suns=sun, observers=obs)
                timings["prepare"].append(perf_counter()-t)
                hashes[kind] = digest(grid.rc, grid.slopes, sun, obs)

            def run(scenario, kind, image, world, law, sigma, gain, depth=None):
                image.flags.writeable = False
                geo = geos[kind]
                t0 = perf_counter()
                pred = solve(image, geo)
                t1 = perf_counter()
                old = controls(image, geo)
                t2 = perf_counter()
                timings["solve"].append(t1-t0)
                timings["all_controls"].append(t2-t1)
                info = asdict(pred)
                info["main_m"] = info.pop("depth_m")
                row = dict(group=group, scenario=scenario, world=world, law=law, rotated=int(rotate),
                           noise=sigma, gain=gain, image_sha=digest(image), geometry_sha=hashes[kind],
                           **old, **info)
                rows.append((row, depth))

            for world in WORLD:
                for law, sigma, gain, image, ss, oo in generate(group, rotate, world, anchor):
                    assert np.array_equal(ss, sun) and np.array_equal(oo, obs)
                    primary = gain == 1. and law != "mix"
                    run("original" if primary else "extra", "base", image, world, law, sigma, gain)
                    if primary:
                        for key in ("offset", "width"):
                            run(key, key, image, world, law, sigma, gain)
            for d in (.05, .2, .5):
                for law, sigma, image in custom(group, anchor, sun, obs, d):
                    run("shallow", "base", image, "P", law, sigma, 1., d)
            if not rotate:
                (law, sigma, image), = custom(group, anchor, sun, obs, 0.)
                run("highfreq", "base", image, "F", law, sigma, 1., 0.)
        print("predictions A", group, len(rows), flush=True)
    assert len(rows) == 1544
    for key, values in timings.items():
        ms = 1000.*np.asarray(values[1:])
        print(key, "warm n/mean/median/p95/max ms", len(ms),
              *(round(x, 4) for x in (ms.mean(), *np.percentile(ms, (50, 95)), ms.max())))
    return rows


def grade(predictions):
    with (HERE.parent/"unknown_law/predictions.csv").open(encoding="ascii", newline="") as f:
        archive = {(int(r["group"]), r["world"], r["law"], int(r["rotated"]),
                    float(r["noise"]), float(r["gain"])): r for r in csv.DictReader(f)}
    assert len(archive) == 864
    checked = set()
    rows = []
    for i, (r, d) in enumerate(predictions):
        if r["scenario"] in ("original", "extra"):
            key = tuple(r[k] for k in ("group", "world", "law", "rotated", "noise", "gain"))
            old = archive[key]
            assert r["image_sha"] == old["image_sha"] and r["geometry_sha"] == old["geometry_sha"]
            for k in ("geom_m", "endpoint_m", "profile_m"):
                assert abs(r[k]-float(old[k])) < 1.e-10
            checked.add(key)
        if d is None:
            d = truth(r["group"], r["world"]).depth
        delta = {k+"_ae": abs(r[k+"_m"]-d) for k in METHODS}
        assert np.isfinite([r["score"], *delta.values(), r["kappa"], r["eta"]]).all()
        assert r["score"] >= 0. and 0. <= r["weight"] <= 1.
        rows.append(dict(case=i, **r, target_m=d, **delta))
    assert checked == set(archive)
    print("input digests and controls reproduced", len(checked))
    return rows


def summarize(rows):
    buckets = defaultdict(list)
    for r in rows:
        scenario = r["scenario"]
        if scenario == "shallow":
            scenario += str(r["target_m"])
        def put(layer, tag):
            buckets[scenario, r["world"], layer, tag].append(r)
        put("all", "all")
        if r["world"] != "P":
            buckets[scenario, "MF", "all", "all"].append(r)
        put("group", r["group"])
        if scenario != "highfreq":
            for name in ("law", "rotated", "noise", "gain"):
                put(name, r[name])
            put("cell", "/".join(str(r[f]) for f in ("law", "rotated", "noise", "gain")))
    for (scenario, world, layer, key), block in buckets.items():
        n = len(block)
        means = {k+"_mae": np.mean([r[k+"_ae"] for r in block]) for k in METHODS}
        peaks = {k+"_max": max(r[k+"_ae"] for r in block) for k in METHODS}
        worst = max(block, key=lambda r: r["main_ae"])
        scores = [r["score"] for r in block]
        misses = sum(r["main_m"] < r["target_m"]/2 for r in block) if world == "P" else None
        high = sum(r["main_m"] > 1.5*r["target_m"] for r in block) if world == "P" else None
        yield dict(scenario=scenario, world=world, layer=layer, tag=key, n=n, **means, **peaks,
                   main_worst=worst["case"], below_half=misses, above_1p5=high,
                   edges=sum(r["edge"] for r in block),
                   score_min=min(scores), score_median=np.median(scores), score_max=max(scores))


def ranking(rows):
    """Pairwise, within each independent base group. Every flat image counts."""
    for target in ("original", .05, .2, .5):
        wins = []
        for g in range(8):
            sub = [r for r in rows if r["group"] == g]
            pos = [r for r in sub if r["world"] == "P" and
                   ((target == "original" and r["scenario"] == "original") or
                    (target != "original" and r["scenario"] == "shallow" and r["target_m"] == target))]
            neg = [r for r in sub if r["world"] != "P" and r["scenario"] in ("original", "extra")]
            assert len(pos) == (8 if target == "original" else 12) and len(neg) == 72
            win = np.subtract.outer([r["score"] for r in pos], [r["score"] for r in neg])
            rate = np.mean((win > 0.)+.5*(win == 0.))
            wins.append(rate)
            lo, hi = min(pos, key=lambda x: x["score"]), max(neg, key=lambda x: x["score"])
            yield dict(level=target, group=g, n_pos=len(pos), n_neg=len(neg), rate=rate,
                       weakest_p=lo["case"], strongest_flat=hi["case"],
                       win_all=lo["score"] > hi["score"], ties=int(np.sum(win == 0.)))
        print("within-group rank", target, np.mean(wins), min(wins))


def main(write):
    t = perf_counter()
    rows = grade(infer())
    summary = list(summarize(rows))
    for r in summary:
        if r["layer"] == "all":
            print(r["scenario"], r["world"], r["n"],
                  " ".join("%s=%.5f"%(m, r[m+"_mae"]) for m in METHODS),
                  "max %.5f (old %.5f)"%(r["main_max"], r["profile_max"]),
                  r["main_worst"], r["below_half"], r["above_1p5"])
    rank = list(ranking(rows))
    for file, data in (("predictions", rows), ("summary", summary), ("ranking", rank)):
        report(HERE/(file+".csv"), data, write)
    print("seconds", round(perf_counter()-t, 3))
    if sys.platform == "win32":
        import ctypes as ct
        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("rest", ct.c_size_t*7)]
        mem = Counters()
        mem.size = ct.sizeof(mem)
        ok = ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(mem), mem.size)
        assert ok and 0 < mem.peak < 1_000_000_000
        print("peak working set MiB", round(mem.peak/2**20, 2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", action="store_true")
    main(parser.parse_args().record)
