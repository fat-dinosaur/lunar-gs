"""Post-score implications of fixed moves. Uses truth only for diagnostics."""
import csv

import numpy as np

from run import CACHE, MASK, samples, write
from model import D, image_costs, paths


def verify():
    def load(name):
        with (CACHE / name).open(encoding="utf-8-sig") as f:
            return {(r["group"], r["scene"], r["arm"]): r for r in csv.DictReader(f)}
    scores, replay = load("scores.csv"), load("recheck.csv")
    assert len(scores) == 144 and scores.keys() == replay.keys()
    for key, record in replay.items():
        for field, value in record.items():
            if field.endswith(("_px", "_m")) and value:
                assert abs(float(scores[key][field]) - float(value)) <= 5.01e-11
            else:
                assert scores[key][field] == value


def diagnostics(x, truth, p):
    d = truth["disparity"][MASK]
    one = truth["visible"].sum(0)[MASK] == 1
    h = p["seed"]
    # Fixed R286 single-eye rejection bound. Same Q, same label dictionary.
    cost = image_costs(x)
    joint = paths(cost.mean(0), x[0])[MASK]
    np.testing.assert_array_equal(D[joint.argmin(-1)], h)
    Q = joint.min(-1)
    single = np.minimum(paths(cost[0], x[0]), paths(cost[1], x[0]))[MASK]
    B = np.where(abs(D - d[..., None]) <= 1., single, np.inf).min(-1)
    test = one & (h-d > 1.)
    blocked = test & (B >= Q)
    assert not np.any(blocked & (abs(p["witness"]-d) <= 1))
    # Every selector choosing the old seed or any near move to a larger label,
    # while fixing all far decisions. The unrestricted continuous near oracle
    # can only help a good seed with h < d, at best reaching exact d.
    delta = abs(p["far"]-d)-abs(h-d)
    good = abs(h-d) <= .5
    # The fixed near proposal comes from open. At all other sites far already
    # equals the forced result (either the seed or its accepted far proposal).
    allow = p["open"] > h
    assert np.all(p["far"][allow] == h[allow])
    best = np.where(allow, np.minimum(abs(h-d), abs(p["open"]-d)), abs(p["far"]-d))
    # Further relax: any continuous estimate >= h at *every* non-far site.
    ideal = np.where(p["far"] == h, np.maximum(h-d, 0.), abs(p["far"]-d))
    assert np.all(ideal <= best) and np.all(best <= abs(p["main"]-d))
    # Good seeds are within one label interval in absolute disparity
    # (0.5 px = one full step). On non-far sites, h and h+0.5 suffice
    # for the relaxed grid optimum allowing every larger label.
    grid = np.where((p["far"] == h) & (h < D[-1]),
                    np.minimum(abs(h-d), abs(h+.5-d)), abs(p["far"]-d))
    assert np.all(grid[good] <= best[good])
    # Sorting these losses gives the fewest rollbacks of accepted far moves
    # required when the near selector is an oracle.
    positive = delta[good & (p["far"] < h) & (delta > 0)]
    gross = abs(h-d) > 1
    near = p["main"] > h
    far = p["main"] < h
    changed = p["main"] != p["rays"]
    return dict(one_near_bad=test.sum(), locked=blocked.sum(),
                locked_equal=(test & (B == Q)).sum(),
                reverse_one_bad=(one & (abs(p["reverse"]-d) > 1)).sum(),
                reverse_unlocked=(blocked & (abs(p["reverse"]-d) <= 1)).sum(),
                main_unlocked=(blocked & (abs(p["main"]-d) <= 1)).sum(),
                near_count=near.sum(), near_fixed=(near & gross & (abs(p["main"]-d) <= 1)).sum(),
                near_lost=(near & ~gross & (abs(p["main"]-d) > 1)).sum(),
                far_count=far.sum(), far_fixed=(far & gross & (abs(p["main"]-d) <= 1)).sum(),
                far_lost=(far & ~gross & (abs(p["main"]-d) > 1)).sum(),
                fine_n=good.sum(), far_delta_sum=delta[good].sum(dtype=float),
                near_best_sum=(best[good] - abs(h[good]-d[good])).sum(dtype=float),
                positive=positive, grid_sum=(grid[good]-abs(h[good]-d[good])).sum(dtype=float),
                relaxed_sum=(ideal[good] - abs(h[good]-d[good])).sum(dtype=float),
                changed_by_segments=changed.sum(),
                span_fixed=((abs(p["rays"]-d) > 1) & (abs(p["main"]-d) <= 1)).sum(),
                span_lost=((abs(p["rays"]-d) <= 1) & (abs(p["main"]-d) > 1)).sum())


def analyze():
    verify()
    stats = {}
    for group, i, x, _, truth in samples():
        with np.load(CACHE / group / f"{i}.npz") as archive:
            result = diagnostics(x, truth, {k: archive[k][MASK] for k in archive.files})
        stats.setdefault(group, []).append(result)
    rows = []
    for group, cases in stats.items():
        total = {k: sum(r[k] for r in cases) for k in cases[0] if k != "positive"}
        total["positive"] = np.concatenate([r["positive"] for r in cases])
        for i, record in [*enumerate(cases), ("pooled", total)]:
            losses = np.sort(record.pop("positive"))[::-1]
            surplus = record["near_best_sum"] - .02 * record["fine_n"]
            saving = np.r_[0., np.cumsum(losses)]
            m = int(np.searchsorted(saving, surplus))
            assert m <= len(losses) and saving[m] >= surplus
            assert not m or saving[m-1] < surplus
            row = dict(group=group, scene=i, **record, min_rollbacks=m,
                       before_shortfall=surplus - saving[m-1] if m else None,
                       after_slack=saving[m] - surplus)
            for field in ("far_delta", "near_best", "grid", "relaxed"):
                row[field] = record[field+"_sum"] / record["fine_n"]
            rows.append(row)
        print(rows[-1])
    write("audit.csv", rows)


if __name__ == "__main__":
    analyze()
