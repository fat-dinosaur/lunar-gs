"""Separate preflight and score stages. No solver call from this file."""
import csv
import hashlib
import json
import sys

import numpy as np

from predict import CACHE, HERE, ARMS, packed, key, signature


def examples(folder):
    if folder == "fresh":
        from challenge.generator import render
        with (HERE / "challenge" / "inputs.csv").open(encoding="utf8") as f:
            hashes = {int(r["i"]): r["images_sha256"] for r in csv.DictReader(f)}
        for i in range(8):
            images, camera, truth = render(i)
            assert set(camera) == {"f", "b", "cx", "cy"}
            assert hashlib.sha256(packed(images)).hexdigest() == hashes[i].lower()
            params = np.array([camera[k] for k in ("f", "b", "cx", "cy")], dtype=float)
            yield i, images, params, truth
    elif folder in ("trial", "dev"):
        sys.path.append(str(HERE.parent / "R273"))
        from scene.generator import render
        for i in range(6):
            images, truth = render(i)
            yield i, images, np.array([96., .15, 51.5, 27.5]), truth
    else:
        raise ValueError(folder)


def prepare(folder):
    place = CACHE / folder / "in"
    place.mkdir(exist_ok=True, parents=True)
    for _, images, params, _ in examples(folder):
        np.savez(place / (key(images, params) + ".npz"), images=images, calibration=params)
    print("prepared", len(list(place.glob("*.npz"))))


def generate_rows(scene, data):
    truth, views, edge, fb = [data[k] for k in ("truth", "views", "edge", "fb")]
    seed = np.abs(data["none"] - truth)
    for name, mask in (("all", np.ones_like(truth, bool)), ("one", views == 1),
                       ("both", views == 2), ("neither", views == 0), ("edge", edge)):
        for arm in ARMS:
            d = data[arm]
            err = np.abs(d - truth)
            zerr = fb * np.abs(1. / d - 1. / truth)
            fine = mask & (seed <= .5)
            wrong = mask & (seed > 1)
            lost = mask & (seed <= 1) & (err > 1)
            fixed = wrong & (err <= 1)
            assert (err[mask] > 1).sum() == wrong.sum() + lost.sum() - fixed.sum()
            yield dict(scene=scene, area=name, arm=arm, n=mask.sum(),
                       mae_px=err[mask].mean() if mask.any() else None,
                       mae_m=zerr[mask].mean() if mask.any() else None,
                       bad=(err[mask] > 1).sum(), fixed=fixed.sum(), lost=lost.sum(),
                       changed=(d[mask] != data["none"][mask]).sum(),
                       nearer=(d[mask] > data["none"][mask]).sum(),
                       fine_n=fine.sum(), fine_lost=(err[fine] > .5).sum(), fine_bad=(err[fine] > 1).sum(),
                       fine_px=err[fine].mean() if fine.any() else None,
                       fine_m=zerr[fine].mean() if fine.any() else None)


def gates(rows, n):
    table = {(r["scene"], r["area"], r["arm"]): r for r in rows}
    def val(arm, field, area="all", i="pool"):
        return table[i, area, arm][field]
    occlusion = [i for i in range(n) if val("none", "n", "one", i) > 0]
    assert len(occlusion) == n - 2
    for opponent in ("none", "box2", "panel", "unseen"):
        wins = sum(val("witness", "mae_px", "one", i) < val(opponent, "mae_px", "one", i)
                   for i in occlusion)
        delta = val("witness", "mae_px") - val(opponent, "mae_px")
        ratio = val("witness", "mae_px", "one") / val(opponent, "mae_px", "one")
        fine = val("witness", "fine_px") - val(opponent, "fine_px")
        bad = val("witness", "bad") - val(opponent, "bad")
        if opponent == "none":
            ok = ratio <= .90 and bad < 0 and fine <= .02 and wins >= n - 3
        elif opponent == "box2":
            ok = delta < 0 and ratio < 1 and bad < 0 and fine <= 0
        else:
            ok = ratio <= .95 and bad < 0 and fine <= 0
        yield dict(opponent=opponent, one_ratio=ratio, delta_px=delta, delta_bad=bad,
                   delta_fine=fine, wins=wins, passed_this_comparison=int(ok))


def dump(root, name, rows):
    with (root / name).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                          for k, v in r.items()})
    original = HERE / f"{root.name}_{name}"
    if original.exists():
        assert original.read_text(encoding="utf8") == (root / name).read_text(encoding="utf8")


def score(folder):
    root = CACHE / folder
    seals = json.loads((root / "seal.json").read_text(encoding="ascii"))
    pre = HERE / f"{folder}_seal.json"
    if pre.exists():
        assert seals == json.loads(pre.read_text(encoding="ascii"))
    cases, rows = [], []
    for i, images, params, truth in examples(folder):
        name = key(images, params)
        with np.load(root / "out" / (name + ".npz"), allow_pickle=False) as record:
            data = dict(record)
        assert signature(data) == seals.pop(name)
        subset = {arm: data[arm][4:52, 18:86] for arm in ARMS}
        subset.update(truth=truth["disparity"][4:52, 18:86],
                      views=truth["visible"][:, 4:52, 18:86].sum(0),
                      edge=truth["edge"][4:52, 18:86], fb=np.full((48, 68), params[0]*params[1]))
        cases.append(subset)
        rows.extend(generate_rows(i, subset))
    assert not seals
    pooled = {k: np.stack([c[k] for c in cases]) for k in cases[0]}
    rows.extend(generate_rows("pool", pooled))
    report = list(gates(rows, len(cases)))
    dump(root, "scores.csv", rows)
    dump(root, "gates.csv", report)
    for row in report:
        print(row)
    for r in rows:
        if r["scene"] == "pool" and r["area"] in ("one", "all"):
            print(r["area"], r["arm"], *(round(float(r[k]), 5)
                                         for k in ("mae_px", "bad", "fixed", "lost", "fine_px", "fine_bad")))


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]](sys.argv[2])
