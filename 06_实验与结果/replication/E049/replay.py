"""Replay E049 from the locked archives on CPU. Run under Python 3.12 without -O."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from bound import boundary, check_bound, neighborhood, sum_bool, synthetic


RECORDS = Path(__file__).resolve().parents[2] / "records"
ORIG = RECORDS / "E049"
TOPS = tuple(range(80, 1100, 192))
TAGS = "XNMG"
MODES = ("zero", *TAGS)
SITES = ("A", "B", "C")
SOURCES = ("sgbm", "photo")


def verify(path, expected):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected, path.name
    return path


def load(path):
    return json.loads(path.read_text("utf8"))


def arrays(path, expected, *keys):
    with np.load(verify(path, expected), allow_pickle=False) as arch:
        return [arch[k] for k in keys]


def table(name, keys, hashes):
    with verify(ORIG / name, hashes[name]).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {tuple(r[k] for k in keys): r for r in rows}
    assert len(rows) == len(index)
    return index


def blocks(root, lock, pair, source, valid, disparity, q, fb):
    shape = disparity.shape
    assert shape == q.shape == (1216, 1936)
    gathered = defaultdict(list)
    support = np.zeros(shape, bool)
    count = defaultdict(int)
    max_delta, max_depth_error, over_budget = 0., 0., 0
    min_weight = 1.
    for y in TOPS:
        name = f"{pair}_{source}_{y}"
        entry, folder = lock["blocks"][name], root / name
        info = load(verify(folder / "done.json", entry["completion"]))
        assert (info["key"], info["source"], info["top"]) == (pair, source, y)
        assert info["files"] == entry["files"]

        def read(tag, *fields):
            fn = tag + ".npz"
            return arrays(folder / fn, entry["files"][fn], *fields)

        mask, d, raw, patch, image, weight = read(
            "init", "mask", "start", "raw", "patch", "zero", "weight")
        sl = slice(y, y + 96)
        np.testing.assert_array_equal(mask, valid[sl] & np.isfinite(disparity[sl]))
        np.testing.assert_array_equal(d, disparity[sl][mask])
        assert entry["kernels"] == info["count"] == sum_bool(mask)
        assert d.min() > .8 and d.dtype == raw.dtype == np.float32
        np.testing.assert_array_equal(raw, (fb / d.astype(float)).astype(np.float32))
        count["kernels"] += d.size
        target = q[sl].copy()
        target[:16] = target[80:] = False
        fixed = target & mask
        support[sl] = fixed
        pick = target[mask]
        count["q"] += sum_bool(target)
        count["fixed"] += sum_bool(fixed)
        imgs = {"zero": (image, weight)}
        gathered["raw"].append(raw[pick])
        gathered["T"].append(patch[pick])
        for tag in TAGS:
            pos, delta, img, w = read(tag, "pos", "dxyz_px", "z", "weight")
            imgs[tag] = img, w
            assert delta.shape == (d.size, 3 if tag == "X" else 1)
            assert np.isfinite(delta).all() and np.isfinite(pos).all()
            dd = delta[:, -1]
            max_delta = max(max_delta, float(np.max(abs(dd))))
            over_budget += sum_bool(abs(dd.astype(float)) > .8)
            # Check stored identity z against independent binary32 evaluation.
            expected = raw * (d / (d + dd))
            max_depth_error = max(max_depth_error, float(np.max(abs(expected-pos[:, 2]))))
            gathered[tag].append(pos[pick, 2])
        common = fixed.copy()
        for mode, (img, w) in imgs.items():
            assert img.shape == w.shape == mask.shape and w.dtype == np.float32
            assert np.isfinite(w).all() and np.isfinite(img).all()
            ok = w.astype(float) >= .1
            count[mode+"_on_initial"] += sum_bool(ok & fixed)
            count[mode+"_on_q"] += sum_bool(ok & target)
            common &= ok
            min_weight = min(min_weight, float(w[fixed].min(initial=1)))
            gathered["r"+mode].append(img[fixed])
        count["intersect"] += sum_bool(common)
        assert np.array_equal(common, fixed)
    domain = np.zeros_like(q)
    for y in TOPS:
        domain[y+16:y+80] = True
    np.testing.assert_array_equal(support, domain & q & np.isfinite(disparity))
    assert count["fixed"] == sum_bool(support)
    vals = {k: np.concatenate(v).astype(float) for k, v in gathered.items()}
    assert all(np.all(x > 0) and np.isfinite(x).all() for x in vals.values())
    centers = {k: vals[k] for k in ("raw", "T", *TAGS)}
    reads = {k: vals["r"+k] for k in MODES}
    checks = dict(max_delta_px=max_delta, deltas_gt08=over_budget, min_weight=min_weight,
                  max_z_replay_m=max_depth_error)
    assert over_budget == 0 and max_depth_error == 0.0
    return support, centers, reads, dict(count), checks


def layers(d42, z42, d, raw, dz, z, edge):
    parts = {"all": np.ones(z.size, bool)}
    for prefix, dist, dep in [("", d42, z42), ("start_", d, raw)]:
        close = abs(dep - z) <= 1
        fine = abs(dist - dz) <= 1
        parts[prefix+"fine"] = close & fine
        parts[prefix+"mid"] = close & ~fine
        parts[prefix+"gross"] = ~close
    for i, label in enumerate(("unknown", "jump", "smooth")):
        parts[label] = edge == i
    return parts


def assess(key, ref, parts, z, centers, reads, errors):
    pair, source = key
    summary = {}
    for view, predictions in [("center", centers), ("read", {"raw": centers["raw"], **reads})]:
        for mode, pred in predictions.items():
            dist = abs(pred-z)
            metrics = {}
            for layer, sel in parts.items():
                label = (pair, source, view, mode, layer)
                row = ref.pop(label)
                n = sum_bool(sel)
                assert n == int(row["n"]), (label, n, row["n"])
                if not n:
                    assert row["mae"] == row["gross"] == ""
                    continue
                e = dist[sel]
                mae = float(e.mean())
                count = sum_bool(e > 1.)
                assert count == int(row["gross"]), (label, count, row["gross"])
                errors.append(abs(mae - float(row["mae"])))
                if layer in ("all", "fine"):
                    metrics[layer] = mae
                if layer == "all":
                    metrics["gross"] = count
            summary[view+"_"+mode] = metrics
    return summary


def compare(m):
    result = {}
    for method in next(iter(m.values())):
        rows = [r[method] for r in m.values()]
        assert len(rows) == 6
        result[method] = dict(mae_mm=np.mean([r["all"] for r in rows])*1000,
                              fine_mm=np.mean([r["fine"] for r in rows])*1000,
                              gross=sum(r["gross"] for r in rows))
        if method in ("center_G", "center_N", "center_M"):
            wins, passed = {}, {}
            for other in ("raw", "T", "N", "M"):
                k = "center_" + other
                if method == k:
                    continue
                wins[other] = sum(all(r[method][s] < r[k][s] for s in ("all", "fine"))
                                  for r in m.values())
                passed[other] = (wins[other] >= 4 and
                    all(sum(r[method][s] - r[k][s] for r in m.values()) < 0
                        for s in ("all", "fine")) and
                    sum(r[method]["gross"] - r[k]["gross"] for r in m.values()) <= 0)
            result[method].update(wins=wins, passed=passed)
    return result


def run(args):
    synthetic()
    man = load(ORIG / "manifest.json")

    def signed(name):
        return load(verify(RECORDS / name, man["inputs"]["06_实验与结果/records/" + name]))

    refs = signed("E042/scores.json")
    sources = signed("E044/predictions.json")
    lock = signed("E049/predictions.json")
    assert lock["settings"] == load(verify(args.train / "settings.json", lock["settings_sha256"]))
    coverage = table("coverage.csv", ["pair", "init"], man["outputs"])
    trials = table("trials.csv", ["pair", "init", "view", "mode", "layer"], man["outputs"])
    assert len(coverage) == 12 and len(trials) == 1560 and len(lock["blocks"]) == 72
    out = dict(numpy=np.__version__, scipy=scipy.__version__, cases={}, overlap={})
    scores, errors = defaultdict(dict), []
    for station in SITES:
        q, z, dz = arrays(args.polar/"eval"/(station+".npz"), refs[station]["reference_sha256"],
                          "q", "depth_m", "disparity_px")
        assert q.dtype == bool and z.dtype == np.float64 and q.sum() == refs[station]["q"]
        assert np.isfinite(z[q]).all() and np.all(z[q] > 0)
        edge = boundary(q, z)
        windows = neighborhood(q, z)
        first = {}
        for angle in (30, 270):
            pair = f"{station}_{angle}"
            data = sources["views"][pair]
            fn = pair + ".npz"
            valid, K, b = arrays(args.polar/"run/inputs"/fn, data["input_sha256"],
                                 "valid_left", "K", "baseline_m")
            fb = float(K[0, 0]) * float(b)
            exact_product = Fraction(float(K[0, 0])) * Fraction(float(b))
            assert np.max(abs(fb/z[q] - dz[q])) < 1e-9
            d42, z42 = arrays(args.polar/"run/predictions"/fn, data["sgbm_sha256"],
                              "disparity_px", "depth_m")
            d44, = arrays(args.corrected/fn, data["prediction_sha256"], "disparity_px")
            np.testing.assert_array_equal(np.isfinite(d42), np.isfinite(d44))
            for source, dist in zip(SOURCES, (d42, d44), strict=True):
                key = pair, source
                name = pair + "_" + source
                s, cen, read, cnt, check = blocks(args.train, lock, pair, source, valid, dist, q, fb)
                cov = coverage.pop(key)
                assert fb == float(cov["fb"])
                assert set(cnt) == set(cov) - {"fb", "pair", "init"}
                assert all(n == int(cov[k]) for k, n in cnt.items()), (name, cnt, cov)
                if source == "sgbm":
                    other_support = s
                else:
                    np.testing.assert_array_equal(s, other_support)
                d = dist[s].astype(float)
                parts = layers(d42[s].astype(float), z42[s].astype(float), d, cen["raw"], dz[s], z[s], edge[s])
                bands = {k: (low[s], high[s]) for k, (low, high) in windows.items()}
                oracle, gross, stuck, detail = check_bound(
                    d, cen["raw"], z[s], edge[s], bands, fb, exact_product, cen, read)
                cen["oracle"] = oracle
                stats = assess(key, trials, parts, z[s], cen, read, errors)
                scores[source][pair] = stats
                out["cases"][name] = dict(geometry=detail, coverage=cnt, checks=check)
                pos = np.flatnonzero(s)
                masks = dict(fixed=pos, gross=pos[gross], stuck=pos[stuck])
                if angle == 30:
                    first[source] = masks
                else:
                    out["overlap"][station+"_"+source] = {
                        k: int(np.intersect1d(v, first[source][k], assume_unique=True).size)
                        for k, v in masks.items()}
                print(name, detail["gross"], detail["stuck"], check, flush=True)
    assert not trials and not coverage
    out["comparison"] = {k: compare(scores[k]) for k in SOURCES}
    out["nonempty_mae_checks"] = len(errors)
    out["max_mae_difference_m"] = max(errors)
    print("Max MAE difference (m)", max(errors))
    assert max(errors) <= 1e-8
    out["totals"] = {}
    for src in SOURCES:
        rows = [item["geometry"] for k, item in out["cases"].items() if k.endswith("_"+src)]
        sums = {key: sum(row[key] for row in rows)
                for key in ("gross", "stuck", "too_far", "too_near", "radius_08002", "radius_0801")}
        for group in ("strata", "read_crossings", "read_gross_new", "local_q", "radius_px",
                      "tolerance_m", "center_effective_gt08"):
            sums[group] = {k: sum(row[group][k] for row in rows) for k in rows[0][group]}
        out["totals"][src] = sums
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    for arg in ("polar", "corrected", "train", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    with args.out.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
