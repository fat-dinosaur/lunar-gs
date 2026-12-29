"""Post-hoc per-ray relaxation. These are lower bounds, never estimator outputs."""
from itertools import product

import numpy as np

from scenes import CROP, examples
from storage import CACHE, HERE, digest, peak, publish, read


def collect(suite, seals):
    for i, key, _, _, truth, _ in examples(suite):
        one = truth["visible"][0][CROP] ^ truth["visible"][1][CROP]
        if not one.any():
            continue
        with np.load(CACHE / "out" / f"{key}.npz", allow_pickle=False) as output:
            result = {}
            for arm in ("none", "reverse", "witness", "panel", "free", "unseen"):
                d = output[arm]
                if arm in ("reverse", "witness"):
                    assert digest(d) == seals[key][arm+"_sha"]
                result[arm] = d[CROP][one]
        with np.load(CACHE / "terms" / f"{key}.npz", allow_pickle=False) as terms:
            result.update(truth=truth["disparity"][CROP][one],
                          q=terms["q"][CROP][one], side=terms["side"][CROP][one])
        yield i, result


def relaxation(suite, scene, data, c, far_only):
    d = np.arange(2, 14.5, .5)
    seed = data["none"][:, None]
    truth = data["truth"][:, None]
    allowed = (d < seed) if far_only else (d != seed)
    cost = data["side"] + c
    q = data["q"][:, None]
    strict = (seed == d) | (allowed & (cost < q))
    relaxed = (seed == d) | (allowed & (cost < q+1.e-12))
    for arm in ("witness", "panel", "unseen") + (() if far_only else ("free",)):
        assert np.all(np.any(strict & (data[arm][:, None] == d), axis=1))
    error = np.abs(d-truth)
    low = np.where(relaxed, error, np.inf).min(axis=1)
    high = np.where(strict, error, np.inf).min(axis=1)
    assert np.isfinite(high).all() and (low <= high).all()
    r = np.abs(data["reverse"]-truth[:, 0])
    w = np.abs(data["witness"]-truth[:, 0])
    return dict(suite=suite, scene=scene, fee=c, far_only=int(far_only), n=len(low),
                extra_labels=(relaxed & ~strict).sum(), extra_improved=(low < high).sum(),
                min_bad=(low > 1).sum(), min_px=low.mean(),
                reverse_bad=(r > 1).sum(), reverse_px=r.mean(),
                witness_bad=(w > 1).sum(), witness_px=w.mean(),
                reverse_saves=((low > 1) & (r <= 1)).sum())


def main():
    seals = {r["input_sha"]: r for r in read(HERE / "seals.csv")}
    rows = []
    for suite, n in (("R273", 6), ("R286", 8)):
        cases = dict(collect(suite, seals))
        assert set(cases) == set(range(2, n))
        cases["pool"] = {k: np.concatenate([c[k] for c in cases.values()]) for k in cases[2]}
        for scene, data in cases.items():
            for fee, flag in product((.003, 0.), (True, False)):
                rows.append(relaxation(suite, scene, data, fee, flag))
    publish("bounds.csv", rows)
    peak()


if __name__ == "__main__":
    main()
