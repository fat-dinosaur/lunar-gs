"""R285. Separate image synthesis, prediction and offline scoring."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import stereo
from R273 import upstream as old

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R285"
ARMS = old.ARMS + stereo.ARMS
SCENES = range(6)
CROP = np.s_[4:52, 18:86]


def digest(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def write(name, rows):
    with (CACHE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()})
    if (HERE / name).exists():
        assert (HERE / name).read_bytes().replace(b"\r\n", b"\n") == (CACHE / name).read_bytes()
        print("reproduced", name)


def prepare():
    from R273.scene.generator import render
    CACHE.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        images, _ = render(scene)
        np.save(CACHE / f"obs-{digest(images)}.npy", images, allow_pickle=False)
    print("prepared six image arrays, no scene numbers or labels saved")


def run():
    assert "R273.scene.generator" not in sys.modules
    files = sorted(CACHE.glob("obs-*.npy"))
    assert len(files) == len(SCENES)
    times = []
    for path in files:
        x = np.load(path, allow_pickle=False)
        x.setflags(write=False)
        key = digest(x)
        assert path.stem == "obs-" + key
        result = {}
        for arm in ARMS:
            start = perf_counter()
            if arm in old.ARMS:
                d = old.reconstruct(x, arm=arm)["disparity"]
            else:
                d = stereo.predict(x, arm)
            times.append(dict(arm=arm, seconds=perf_counter() - start))
            assert d.shape == x[0].shape and np.isin(d, old.D).all()
            result[arm] = d
        assert digest(x) == key and "R273.scene.generator" not in sys.modules
        np.savez(CACHE / f"pred-{key}.npz", **result)
    write("timings.csv", times)
    for arm in ARMS:
        t = [r["seconds"] for r in times if r["arm"] == arm]
        print(arm, f"{np.mean(t):.4f} s per scene", flush=True)


def load(scene):
    from R273.scene.generator import render
    images, truth = render(scene)
    key = digest(images)
    with np.load(CACHE / f"pred-{key}.npz", allow_pickle=False) as pred:
        assert tuple(pred.files) == ARMS
        data = {arm: pred[arm] for arm in ARMS}
    assert all(d.shape == (56, 104) and np.isin(d, old.D).all() for d in data.values())
    signatures = [dict(scene=scene, arm=arm, sha256=digest(d))
                  for arm, d in {"images": images, **data}.items()]
    data.update(truth)
    cropped = {k: v[(...,) + CROP] for k, v in data.items()}
    assert cropped["disparity"].shape == (48, 68) and cropped["visible"].shape == (2, 48, 68)
    return cropped, signatures


def average(values):
    return float(np.mean(values)) if values.size else ""


def evaluate(scene, data):
    truth = data["disparity"]
    count = data["visible"].sum(axis=0)
    masks = {"all": np.ones_like(truth, bool), "edge": data["edge"],
             "one": count == 1, "both": count == 2, "neither": count == 0}
    errors = {arm: np.abs(data[arm] - truth) for arm in ARMS}
    records, pairs = [], []
    for area, mask in masks.items():
        n = int(mask.sum())
        baseline = errors["none"][mask]
        fine, bad0 = baseline <= .5, baseline > 1
        for arm in ARMS:
            d = data[arm][mask]
            e = errors[arm][mask]
            ez = np.abs(14.4 / d - 14.4 / truth[mask])
            bad = e > 1.
            fixed, lost = (bad0 & ~bad).sum(), (~bad0 & bad).sum()
            assert bad.sum() == bad0.sum() - fixed + lost
            records.append(dict(
                scene=scene, area=area, arm=arm, n=n, coverage=average(np.isfinite(d)),
                within_half=(e <= .5).sum(), acc_half=average(e <= .5), acc_one=average(~bad),
                mae_px=average(e), mae_m=average(ez), bad=bad.sum(), seed_bad=bad0.sum(),
                fixed=fixed, lost=lost, net=fixed-lost, fine_n=fine.sum(),
                fine_mae_px=average(e[fine]), fine_mae_m=average(ez[fine]),
                fine_lost=(e[fine] > .5).sum(), fine_bad=bad[fine].sum()))
            if arm in ("box2", "gauss2", "trim", "front", "wide", "guard"):
                r = errors["reverse"][mask]
                fix, damage = (bad & (r <= 1)).sum(), (~bad & (r > 1)).sum()
                pairs.append(dict(
                    scene=scene, area=area, opponent=arm, n=n, fixed=fix,
                    lost=damage, net=fix-damage, lower=(r < e).sum(), higher=(r > e).sum(),
                    mae_delta_px=average(r-e), fine_bad_added=(fine & ~bad & (r > 1)).sum()))
    return records, pairs


def gates(scores, arm, opponent):
    def get(scene, area, method):
        return scores[str(scene), area, method]

    primary, other = get("pool", "all", arm), get("pool", "all", opponent)
    ratio = get("pool", "one", arm)["mae_px"] / get("pool", "one", opponent)["mae_px"]
    wins = sum(get(i, "one", arm)["mae_px"] < get(i, "one", opponent)["mae_px"]
               for i in range(2, 6))
    bad_delta = primary["bad"] - other["bad"]
    fine_delta = primary["fine_mae_px"] - other["fine_mae_px"]
    passed = ratio <= .9 and bad_delta < 0 and fine_delta <= .02 and wins >= 3
    return dict(arm=arm, opponent=opponent, one_ratio=ratio, bad_delta=bad_delta,
                fine_delta=fine_delta, wins=wins, passed=int(passed))


def compare(scores):
    with (HERE.parent / "R273" / "scores.csv").open(encoding="utf-8") as f:
        ref = [r for r in csv.DictReader(f) if r["stress"] == "0"]
    assert len(ref) == 175
    for r in ref:
        s = scores[r["scene"], r["area"], r["arm"]]
        for k in r.keys() & s.keys():
            a = f"{s[k]:.10f}" if isinstance(s[k], float) else str(s[k])
            assert a == r[k], (k, a, r)
    print("checked all common statistics on 175 R273 rows")


def score():
    frames, records, pairs, hashes = [], [], [], []
    for i in SCENES:
        frame, signatures = load(i)
        frames.append(frame)
        hashes.extend(signatures)
    pooled = {k: np.concatenate([f[k] for f in frames], axis=-1) for k in frames[0]}
    for scene, data in [*enumerate(frames), ("pool", pooled)]:
        rows, matched = evaluate(scene, data)
        records.extend(rows)
        pairs.extend(matched)
    scores = {(str(r["scene"]), r["area"], r["arm"]): r for r in records}
    compare(scores)
    tests = [gates(scores, "reverse", x) for x in ("none", "box2", "gauss2")]
    tests.append(gates(scores, "gauss2", "reverse"))
    for name, rows in (("scores.csv", records), ("pairs.csv", pairs),
                       ("gates.csv", tests), ("fingerprints.csv", hashes)):
        write(name, rows)
    for row in tests:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"prepare": prepare, "predict": run, "score": score}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
    try:
        from psutil import Process
        print("peak working set (MiB)", Process().memory_info().peak_wset / 2**20)
    except (ImportError, AttributeError):
        pass
