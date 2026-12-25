"""R007, phase A. Read only E003 protocol, terrain specification and frozen NPZs.

No project modules are imported. Positive paired gain = loss before minus loss after.
The primary unit is a seed, not an image, diameter or comparison.
"""
from collections import Counter
import hashlib
from io import BytesIO
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
REV = "9217db59abe21326b3c05397d510611d75552ac6"
PROT = "06_实验与结果/protocols/E003"
TERRAIN = "05_算法代码/src/lunargs/terrain.py"
W = "PMF"
CORE = np.s_[8:56, 8:56]
SCORES = ("PM", "P", "M", "F", "MF", "PF", "area_mae")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(name):
    return subprocess.check_output(["git", "show", REV+":"+name], cwd=HERE)


def dump(data, pretty=False):
    return json.dumps(data, sort_keys=True, indent=2 if pretty else None, allow_nan=False,
                      default=lambda a: a.tolist())


def coordinates(seed, diameter):
    """Independent continuous specification sampled on central 48x48 ground centres."""
    def stream(i):
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i,)))

    y, x = np.mgrid[8:56, 8:56]*.5-15.75
    rng = stream(0)
    wavelengths = np.geomspace(1.6, 26, 10)
    powers = wavelengths**rng.uniform(.7, .95)
    k = 2*np.pi/wavelengths
    theta, phase = rng.uniform(0, 2*np.pi, (2, 10))
    arg = (x[..., None]*(k*np.cos(theta))+y[..., None]*(k*np.sin(theta))+phase)
    base = np.sum(np.cos(arg)*(powers*.18/(powers@k)), axis=-1)

    rng = stream(1)
    tx, ty = rng.uniform(0, 2.5, 2)
    col = np.floor((x+tx)/2.5).astype(int)
    row = np.floor((y+ty)/2.5).astype(int)
    ix = (row % 64, col % 64)
    a, b = rng.uniform(.8, 1.7, (2, 64, 64))
    dx = x+tx-col*2.5-a[ix]
    dy = y+ty-row*2.5-b[ix]
    width = rng.uniform(.32, .8, (64, 64))[ix]
    rock = rng.uniform(.05, .12, (64, 64))[ix] * (rng.random((64, 64))[ix] < .35)
    base += width*rock*np.maximum(0, 1-(dx**2+dy**2)/width**2)**3

    rng = stream(2)
    cx, cy = rng.uniform(-1.6, 1.6, 2)
    drop = diameter*rng.uniform(.065, .10)
    floor, width, rim, skew, stretch, theta = rng.uniform(
        [.03, .28, .055, .3, 1.025, 0], [.14, .48, .12, .6, 1.10, 2*np.pi])
    X, Y = 2*(x-cx)/diameter, 2*(y-cy)/diameter
    p = (np.cos(theta)*X+np.sin(theta)*Y)/stretch
    q = (np.cos(theta)*Y-np.sin(theta)*X)*stretch
    r = np.hypot(p, q)

    def smooth(a):
        v = np.clip(a, 0, 1)
        return (3-2*v)*v**2

    pit = drop*(smooth((r-floor)/(1-floor))*(1+rim*(1+skew*p)*(1-smooth((r-1)/width)))-1)
    reference = np.array([base+pit, base, base])
    # The measuring annulus is circular, regardless of the truth's ellipticity.
    d2 = X**2+Y**2
    return reference, ((d2 >= .86**2) & (d2 <= 1.1**2), d2 <= .25**2)


def read_inputs(cache, cfg):
    seeds = [int(x.split("-")[1]) for x in cfg["roles"]["evaluation"]]
    check(seeds == [913001+97*i for i in range(32)], "unexpected blocks")
    cases = [(c["key"], s, d) for c in cfg["conditions"]
             for s in seeds[:c["seed_count"]] for d in c["diameters"]]
    expected = {"%s_%d_%d_%s" % (*case, w) for case in cases for w in W}
    paths = sorted(cache.glob("*.npz"))
    check({p.stem for p in paths} == expected and len(paths) == 384, "cache keys")
    methods = cfg["methods"]
    states, signatures, images, hashes, maps = Counter(), set(), set(), {}, {}
    for path in paths:
        data = path.read_bytes()
        hashes[path.name] = sha(data)
        with np.load(BytesIO(data), allow_pickle=False) as f:
            check(len(f.files) == len(set(f.files)) and str(f["tag"]) == path.stem, path.name)
            signatures.add(str(f["signature"]))
            images.add(str(f["image"]))
            for name in methods:
                pred = f[name]
                check(pred.shape == (64, 64) and pred.dtype.kind == "f"
                      and not np.isinf(pred).any(), "bad prediction array")
                state = str(f["status_"+name])
                states[state] += 1
                check(state == "ok" or not np.isfinite(pred).any(), "ambiguous status")
                maps[path.stem, name] = pred[CORE].astype(float)
    info = dict(n_npz=len(paths), n_images=len(images), signatures=sorted(signatures), states=dict(states),
                name_hash_manifest_sha256=sha(dump(hashes).encode()))
    return seeds, cases, maps, info


def measure(h, ref, regions, support):
    rim, floor = regions
    a, b = rim & support, floor & support
    nr, nf, n = a.sum(), b.sum(), support.sum()
    result = dict(n=n, coverage=n/support.size, rim=nr, rim_total=rim.sum(), floor=nf,
                  floor_total=floor.sum(), mae=None, bias=None, signal_sd=None, truth_sd=None,
                  D=None, truth=None, e=None, abs_e=None)
    if n:
        residual = h[support]-ref[support]
        result.update(mae=abs(residual).mean(), bias=residual.mean(), signal_sd=h[support].std(),
                      truth_sd=ref[support].std())
    if nr*4 >= 3*rim.sum() and nf*4 >= 3*floor.sum():
        d = np.median(h[a])-np.median(h[b])
        t = np.median(ref[a])-np.median(ref[b])
        result.update(D=d, truth=t, e=d-t, abs_e=abs(d-t))
    return result


def triplet(h, ref, regions, support):
    rows = [measure(z, t, regions, support) for z, t in zip(h, ref)]
    if any(row["e"] is None for row in rows):
        return None
    p, m, f = [v["e"] for v in rows]
    return dict(PM=abs(p-m), P=abs(p), M=abs(m), F=abs(f), MF=abs(m-f), PF=abs(p-f),
                response_PM=rows[0]["D"]-rows[1]["D"], truth_PM=rows[0]["truth"]-rows[1]["truth"],
                response_MF=rows[1]["D"]-rows[2]["D"], response_PF=rows[0]["D"]-rows[2]["D"],
                area_mae=np.mean([v["mae"] for v in rows]),
                eP=p, eM=m, eF=f, D=[v["D"] for v in rows], truth=[v["truth"] for v in rows])


def paired(h, g, ref, regions):
    # Six maps and no unrelated estimator.
    support = np.isfinite(np.concatenate([h, g])).all(axis=0)
    old, new = (triplet(z, ref, regions, support) for z in (h, g))
    out = dict(n=support.sum(), rim=(support & regions[0]).sum(), floor=(support & regions[1]).sum(),
               before=old, after=new, gain=None)
    if old is not None and new is not None:
        out["gain"] = {k: old[k]-new[k] for k in SCORES}
    return out


def aggregate(rows, fields):
    return {field: np.mean([r[field] for r in rows if r[field] is not None], axis=0)
            if any(r[field] is not None for r in rows) else None for field in fields}


def block_test(cfg, seeds, pairs):
    pr = cfg["primary"]
    ids = (pr["baseline"], pr["candidate"])
    blocks = []
    for s in seeds:
        gains = [pairs["main", s, d, *ids]["gain"] for d in (8, 12)]
        if any(x is None for x in gains):
            blocks.append(dict(seed=s, gain=None, success=False, missing=True))
            continue
        avg = aggregate(gains, SCORES)
        target = avg["PM"] >= pr["required_mean_gain_m"]
        guards = {k: avg[k] >= -pr["max_added_error_m"] for k in W}
        blocks.append(dict(seed=s, gain=avg, target=target, guard=guards, missing=False,
                           success=target and all(guards.values())))
    valid = [b for b in blocks if not b["missing"]]
    n = len(blocks)
    win = sum(int(b["success"]) for b in blocks)

    def prob(k):
        return sum(math.comb(n, j) for j in range(k, n+1))/2**n

    rng = np.random.default_rng(pr["bootstrap_seed"])
    ix = rng.integers(len(valid), size=(pr["bootstrap_draws"], len(valid))) if valid else None
    intervals = {}
    for k in SCORES:
        values = np.array([b["gain"][k] for b in valid])
        if valid:
            intervals[k] = dict(mean=values.mean(), median=np.median(values), n_positive=(values > 0).sum(),
                                ci95=np.percentile(values[ix].mean(axis=1), [2.5, 97.5]))
    cp = [0 if not win else beta.ppf(.025, win, n-win+1), 1 if win == n else beta.ppf(.975, win+1, n-win)]
    return dict(success=win, n=n, complete=len(valid), p_upper=prob(win), passed=prob(win) <= pr["alpha"],
                needed=min(j for j in range(n+1) if prob(j) <= pr["alpha"]),
                cp95_descriptive=cp, target_only=sum(int(b["target"]) for b in valid),
                guard_only={k: sum(int(b["guard"][k]) for b in valid) for k in W},
                all_guards=sum(int(all(b["guard"].values())) for b in valid),
                intervals=intervals, blocks=blocks)


def grouped(cfg, cases, own, pairs):
    output = {}
    for c in cfg["conditions"]:
        key = c["key"]
        for diameter in [*c["diameters"], *([None] if key == "main" else [])]:
            selection = [case for case in cases if case[0] == key and (diameter is None or case[2] == diameter)]
            one, two = {}, {}
            for method in cfg["methods"]:
                one[method] = {}
                for w in W:
                    rows = [own[(*case, method, w)] for case in selection]
                    stats = aggregate(rows, ["e", "abs_e", "D", "truth", "mae", "bias", "coverage",
                                             "signal_sd", "truth_sd"])
                    stats["n_depth"] = sum(int(r["e"] is not None) for r in rows)
                    stats["min_rim_fraction"] = min(r["rim"]/r["rim_total"] for r in rows)
                    stats["min_floor_fraction"] = min(r["floor"]/r["floor_total"] for r in rows)
                    one[method][w] = stats
            for i, j in cfg["checks"]:
                rows = [pairs[*case, i, j] for case in selection]
                valid = [r for r in rows if r["gain"] is not None]
                fields = [*SCORES, "response_PM", "response_PF", "response_MF", "truth_PM", "eP", "eM", "eF"]
                two[i+"->"+j] = dict(n=len(valid), min_pixels=min(r["n"] for r in rows),
                                      before=aggregate([r["before"] for r in valid], fields),
                                      after=aggregate([r["after"] for r in valid], fields),
                                      gain=aggregate([r["gain"] for r in valid], SCORES))
            output[key+("_"+str(diameter) if diameter else "")] = dict(n=len(selection), own=one, pairs=two)
    return output


def pressure(cfg, seeds, panels, truth):
    """Same seed, 12 m only. Intersect support across both observation conditions as well."""
    out = {}
    for c in cfg["conditions"][1:]:
        key = c["key"]
        variations, relative = {}, []
        for method in cfg["methods"]:
            diff, drift = [], {w: [] for w in W}
            for seed in seeds[:16]:
                ref, masks = truth[seed, 12]
                old, new = [panels[t, seed, 12, method] for t in ("main", key)]
                joint = np.isfinite(np.concatenate([old, new])).all(axis=0)
                a, b = [triplet(h, ref, masks, joint) for h in (old, new)]
                if a is None or b is None:
                    continue
                diff.append({k: b[k]-a[k] for k in (*SCORES, "response_PM")})
                for w, t, h, g in zip(W, ref, old, new):
                    dh = (g-h)[joint]
                    delta = measure(g, t, masks, joint)["D"]-measure(h, t, masks, joint)["D"]
                    drift[w].append(dict(bias=dh.mean(), pixel_change=abs(dh).mean(),
                                         change_sd=dh.std(), abs_D_change=abs(delta), D=delta))
            variations[method] = dict(n=len(diff), delta=aggregate(diff, [*SCORES, "response_PM"]),
                                      drift={w: aggregate(rows, ["bias", "pixel_change", "change_sd",
                                                                "abs_D_change", "D"])
                                             for w, rows in drift.items()})
        for seed in seeds[:16]:
            ref, masks = truth[seed, 12]
            h = np.stack([panels[t, seed, 12, k] for t in ("main", key) for k in ("init_mean", "refined")])
            joint = np.isfinite(h).all(axis=(0, 1))
            stats = [triplet(z, ref, masks, joint) for z in h]
            if all(stats):
                relative.append({k: (stats[2][k]-stats[3][k])-(stats[0][k]-stats[1][k]) for k in SCORES})
        out[key] = dict(methods=variations, n=len(relative), gain_change=aggregate(relative, SCORES))
    return out


def score(cache):
    sources = {name: sha(blob(name)) for name in (PROT+".json", PROT+"_实施.md", TERRAIN)}
    cfg = json.loads(blob(PROT+".json"))
    check(cfg["id"] == "E003" and cfg["primary"]["null_rate"] == .5 and
          cfg["margin_px"] == 8 and cfg["gsd_m"] == .5 and cfg["require_region_fraction"] == .75
          and cfg["kinds"] == list(W) and cfg["primary"]["bootstrap_draws"] == 20000, "wrong protocol")
    seeds, cases, raw, metadata = read_inputs(cache, cfg)
    truth = {(s, d): coordinates(s, d) for s, d in itertools.product(seeds, [8, 12])}
    own, pairs, panels = {}, {}, {}
    for c, s, d in cases:
        ref, regions = truth[s, d]
        for k in cfg["methods"]:
            h = np.array([raw[f"{c}_{s}_{d}_{w}", k] for w in W])
            panels[c, s, d, k] = h
            for w, z, t in zip(W, h, ref):
                own[c, s, d, k, w] = measure(z, t, regions, np.isfinite(z))
        for i, j in cfg["checks"]:
            pairs[c, s, d, i, j] = paired(panels[c, s, d, i], panels[c, s, d, j], ref, regions)
    detail = [[[*idx, val] for idx, val in sorted(data.items())] for data in [own, pairs]]
    shift = cfg["conditions"][-1]["shift_px"] * cfg["gsd_m"]
    angle = np.radians(cfg["conditions"][0]["angles"][1])
    result = dict(revision=REV, sources=sources, cache=metadata, detail_sha256=sha(dump(detail).encode()),
                  python=platform.python_version(), numpy=np.__version__, n_own=len(own), n_pairs=len(pairs),
                  primary=block_test(cfg, seeds, pairs), groups=grouped(cfg, cases, own, pairs),
                  perturbation=pressure(cfg, seeds, panels, truth),
                  right_image_translation_m=dict(dz=-shift/(2*np.sin(angle)), dx=shift/(2*np.cos(angle))))
    return result, own, pairs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = dump(score(args.cache)[0], pretty=True)
    if args.check:
        check(data == (HERE/"sealed.json").read_text("utf8").strip(), "phase A mismatch")
        print("R007 phase A verified")
    else:
        print(data)
