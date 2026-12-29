"""Post-score scalar recount and analysis of reverse's implied eye choices."""
import csv
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np

import stereo
from R273.scene.generator import render

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R285"
AREAS = ("all", "edge", "neither", "one", "both")


def read(name):
    with (CACHE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_mean(row, k, values):
    if not values:
        assert row[k] == ""
    else:
        assert abs(fsum(values) / len(values) - float(row[k])) <= 5.01e-11, (k, row)


def count(row, observations, pair):
    n = len(observations)
    # Records contain per-arm errors in px and m, then seed and reverse errors in px.
    counts = dict(n=n, within_half=sum(a <= .5 for a, *_ in observations),
                  bad=sum(a > 1 for a, *_ in observations),
                  seed_bad=sum(b > 1 for _, _, b, _ in observations),
                  fixed=sum(a <= 1 < b for a, _, b, _ in observations),
                  lost=sum(b <= 1 < a for a, _, b, _ in observations))
    fine = [r for r in observations if r[2] <= .5]
    counts.update(fine_n=len(fine), fine_bad=sum(a > 1 for a, *_ in fine),
                  fine_lost=sum(a > .5 for a, *_ in fine), net=counts["fixed"]-counts["lost"])
    for name, val in counts.items():
        assert int(row[name]) == val, (name, row)
    check_mean(row, "coverage", [1] * n)
    check_mean(row, "acc_half", [a <= .5 for a, *_ in observations])
    check_mean(row, "acc_one", [a <= 1 for a, *_ in observations])
    for j, name in enumerate(("mae_px", "mae_m")):
        check_mean(row, name, [r[j] for r in observations])
        check_mean(row, "fine_" + name, [r[j] for r in fine])
    if pair is not None:
        fixes = sum(d <= 1 < a for a, _, _, d in observations)
        losses = sum(a <= 1 < d for a, _, _, d in observations)
        values = dict(n=n, fixed=fixes, lost=losses, net=fixes-losses,
                      lower=sum(d < a for a, _, _, d in observations),
                      higher=sum(d > a for a, _, _, d in observations),
                      fine_bad_added=sum(a <= 1 < d for a, _, _, d in fine))
        for name, val in values.items():
            assert int(pair[name]) == val, (name, pair)
        check_mean(pair, "mae_delta_px", [d - a for a, _, _, d in observations])


def trace(x, maps):
    # Replay without labels. Recompute reverse's winning state for every candidate.
    costs = stereo.image_costs(x)
    active, dropped = [], []
    for i, s in enumerate(stereo.SIDES):
        side = x[i + 1]
        rev = stereo.paths(stereo.pair_cost(side, x[0], -s), side)
        v, f = stereo.margins(rev, s)
        active.append(costs[i] + v / 2)
        dropped.append(.018 + f + np.minimum(.02, np.maximum(0., .02 + f - v)))
    price = np.stack([active[0] + active[1], active[0] + dropped[1],
                      dropped[0] + active[1]]) / 2
    np.testing.assert_array_equal(stereo.winner(price.min(0), x[0]), maps["reverse"])
    # 0 uses both, 1 left only, 2 right only. Ties choose the first state.
    return price.argmin(0)


def diagnose(scene, maps, gt, choices):
    y, x = np.mgrid[4:52, 18:86]
    vis, true = gt["visible"][:, y, x], gt["disparity"][y, x]
    old, new = maps["none"][y, x], maps["reverse"][y, x]
    init, err = np.abs(old - true), np.abs(new - true)
    events = {"all": np.ones_like(err, bool), "fixed": (init > 1) & (err <= 1),
              "fine_bad": (init <= .5) & (err > 1)}
    for name, d in (("seed", old), ("chosen", new), ("nearest", true)):
        j = np.abs(stereo.D - d[..., None]).argmin(-1)
        state = choices[y, x, j]
        # When one view is blocked, dropping the true visible side picks the wrong eye.
        wrong = ((state == 1) & vis[1]) | ((state == 2) & vis[0])
        for event, subset in events.items():
            for k in (0, 1, 2):
                m = subset & (vis.sum(0) == k)
                yield dict(scene=scene, at=name, event=event, views=k, n=m.sum(),
                           used_both=(m & (state == 0)).sum(),
                           dropped_visible=(m & wrong).sum(),
                           dropped_hidden=(m & ~wrong & (state != 0)).sum())


def verify_gates(scores):
    tests = read("gates.csv")
    assert len(tests) == 4
    for r in tests:
        method, other = r["arm"], r["opponent"]

        def single(s, arm):
            return float(scores[str(s), "one", arm]["mae_px"])

        a, b = [scores["pool", "all", arm] for arm in (method, other)]
        ratio = single("pool", method) / single("pool", other)
        wins = sum(single(i, method) < single(i, other) for i in range(2, 6))
        delta = int(a["bad"]) - int(b["bad"])
        damage = float(a["fine_mae_px"]) - float(b["fine_mae_px"])
        ok = ratio <= .9 and wins >= 3 and delta < 0 and damage <= .02
        assert abs(ratio - float(r["one_ratio"])) < 5.e-10
        assert abs(damage - float(r["fine_delta"])) < 2.e-10
        assert (wins, delta, int(ok)) == tuple(int(r[k]) for k in ("wins", "bad_delta", "passed"))


def main():
    scores = {(r["scene"], r["area"], r["arm"]): r for r in read("scores.csv")}
    pairs = {(r["scene"], r["area"], r["opponent"]): r for r in read("pairs.csv")}
    hashes = {(int(r["scene"]), r["arm"]): r["sha256"] for r in read("fingerprints.csv")}
    assert len(scores) == 420 and len(pairs) == 210 and len(hashes) == 78
    traces, pool = [], {}
    for scene in range(6):
        x, gt = render(scene)
        key = sha256(x.astype("<f8").tobytes()).hexdigest()
        assert key == hashes[scene, "images"]
        with np.load(CACHE / f"pred-{key}.npz", allow_pickle=False) as z:
            maps = {k: z[k] for k in z.files}
        assert len(maps) == 12
        traces.extend(diagnose(scene, maps, gt, trace(x, maps)))
        for arm, pred in maps.items():
            assert hashes[scene, arm] == sha256(pred.astype("<f8").tobytes()).hexdigest()
            assert np.isin(pred, np.arange(2., 14.5, .5)).all()
            groups = {k: [] for k in AREAS}
            for y in range(4, 52):
                for u in range(18, 86):
                    t = float(gt["disparity"][y, u])
                    d = float(pred[y, u])
                    r = (abs(d-t), abs(14.4/d - 14.4/t), abs(float(maps["none"][y, u])-t),
                         abs(float(maps["reverse"][y, u])-t))
                    groups["all"].append(r)
                    groups[AREAS[2 + int(sum(gt["visible"][:, y, u]))]].append(r)
                    if gt["edge"][y, u]:
                        groups["edge"].append(r)
            for area, group in groups.items():
                key = (str(scene), area, arm)
                count(scores[key], group, pairs.get(key))
                pool.setdefault(("pool", area, arm), []).extend(group)
    for key, group in pool.items():
        count(scores[key], group, pairs.get(key))
    verify_gates(scores)
    for r in traces:
        assert r["n"] == r["used_both"] + r["dropped_visible"] + r["dropped_hidden"]
        row = scores[str(r["scene"]), AREAS[2+r["views"]], "reverse"]
        assert r["n"] == int(row["n" if r["event"] == "all" else r["event"]])
    with (CACHE / "choices.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(traces[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(traces)
    if (HERE / "choices.csv").exists():
        assert (HERE / "choices.csv").read_bytes().replace(b"\r\n", b"\n") == (CACHE / "choices.csv").read_bytes()
    print("OK: 420 score rows, 210 pairs, 4 gates, 78 fingerprints, reverse replay and 162 choice rows")


if __name__ == "__main__":
    main()
