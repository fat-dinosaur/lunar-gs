"""R297. One development replay per method. Truth kept outside predict()."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from model import ARMS, D, image_costs, paths, predict

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R297"
BATCHES = {"dev6": 6, "dev8": 8}
MASK = np.s_[4:52, 18:86]


def samples():
    sys.path.insert(0, str(HERE.parent))
    try:
        from R273.scene import generator as a
        from R286.challenge import generator as b
    finally:
        sys.path.pop(0)
    for group, n in BATCHES.items():
        for i in range(n):
            if group == "dev6":
                images, truth = a.render(i)
                cam = dict(f=a.F, b=a.B, cx=a.CX, cy=a.CY)
            else:
                images, cam, truth = b.render(i)
            yield group, i, images, cam, truth


def prepare():
    for group, i, images, cam, _ in samples():
        dest = CACHE / "inputs" / group
        dest.mkdir(exist_ok=True, parents=True)
        np.savez(dest / f"{i}.npz", images=images, **cam)


def digest(images, cam, outputs):
    h = hashlib.sha256()
    for item in [images, [cam[k] for k in ("f", "b", "cx", "cy")]]:
        h.update(np.asarray(item, dtype="<f8").tobytes())
    for key in sorted(outputs):
        h.update(key.encode("ascii"))
        h.update(np.asarray(outputs[key], dtype="<f8").tobytes())
    return h.hexdigest()


def batch():
    assert not any(name.endswith(".generator") for name in sys.modules)
    timing = {k: [] for k in ARMS}
    seals = {}
    for group, n in BATCHES.items():
        (CACHE / group).mkdir(exist_ok=True)
        for i in range(n):
            with np.load(CACHE / "inputs" / group / f"{i}.npz", allow_pickle=False) as data:
                assert set(data.files) == {"images", "f", "b", "cx", "cy"}
                x = data["images"]
                x.setflags(write=False)
                cam = {k: float(data[k]) for k in ("f", "b", "cx", "cy")}
            out = {}
            for method in ARMS:
                start = perf_counter()
                out[method] = predict(x, cam, method)
                timing[method].append(perf_counter() - start)
                assert out[method].shape == (56, 104) and np.isin(out[method], D).all()
            for a, b in (("main", "open"), ("far", "open"), ("rays", "rays_open")):
                assert np.all((out[a] == out[b]) | (out[a] == out["seed"]))
            assert np.array_equal(out["far"], np.minimum(out["main"], out["seed"]))
            seals[f"{group}/{i}"] = digest(x, cam, out)
            np.savez(CACHE / group / f"{i}.npz", **out)
    (CACHE / "digest.json").write_text(json.dumps(seals, indent=2)+"\n", encoding="ascii")
    for arm in ARMS:
        print(arm, round(np.mean(timing[arm]), 5))
    try:
        from psutil import Process
        print("peak MiB", Process().memory_info().peak_wset / 2**20)
    except (ImportError, AttributeError):
        pass


def rows_for(group, scene, record):
    d, z, eyes = record["truth"], record["fb"], record["eyes"]
    seed = record["seed"]
    fine = abs(seed-d) <= .5
    initial = abs(seed-d) > 1
    one = eyes == 1
    for a in ARMS:
        val = record[a]
        err = abs(val-d)
        bad = err > 1.
        fixed, lost = (initial & ~bad).sum(), (~initial & bad).sum()
        assert bad.sum() == initial.sum()-fixed+lost
        yield dict(group=group, scene=scene, arm=a, n=d.size, bad=bad.sum(), fixed=fixed,
                   lost=lost, mae_px=err.mean(), mae_m=abs(z/val-z/d).mean(),
                   fine_n=fine.sum(), fine_px=err[fine].mean(), one_n=one.sum(),
                   one_px=err[one].mean() if one.any() else None,
                   one_bad=(one & bad).sum(), fine_bad=(fine & bad).sum(),
                   fine_lost=(fine & (err > .5)).sum(), near=(val > seed).sum(),
                   far=(val < seed).sum())


def write(name, rows):
    path = CACHE / name
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})
    if (HERE / name).exists():
        assert (HERE / name).read_text() == path.read_text()


def score():
    seals = json.loads((CACHE / "digest.json").read_text())
    if (HERE / "digest.json").exists():
        assert seals == json.loads((HERE / "digest.json").read_text())
    cases = {key: [] for key in BATCHES}
    rows, gates = [], []
    for group, i, x, cam, truth in samples():
        with np.load(CACHE / group / f"{i}.npz", allow_pickle=False) as f:
            out = dict(f)
        assert digest(x, cam, out) == seals.pop(f"{group}/{i}")
        item = {a: out[a][MASK] for a in ARMS}
        item.update(truth=truth["disparity"][MASK], eyes=truth["visible"].sum(0)[MASK],
                    fb=np.full((48, 68), cam["f"]*cam["b"]))
        cases[group].append(item)
        rows.extend(rows_for(group, i, item))
    assert not seals
    for group, items in cases.items():
        pool = {k: np.stack([r[k] for r in items]) for k in items[0]}
        table = {r["arm"]: r for r in rows_for(group, "pooled", pool)}
        rows.extend(table.values())
        seed, rev, wit = [table[k] for k in ("seed", "reverse", "witness")]
        for a, r in table.items():
            delta = r["fine_px"] - seed["fine_px"]
            protected = delta <= .02
            target = protected and r["bad"] <= rev["bad"] and r["one_px"] <= rev["one_px"]
            trade = protected and r["bad"] < wit["bad"] and r["one_px"] < wit["one_px"]
            gates.append(dict(group=group, arm=a, delta_fine=delta, protection=int(protected),
                              matches_witness_fine=int(r["fine_px"] <= wit["fine_px"]),
                              joint=int(target), secondary=int(trade)))
            print(group, a, r["bad"], r["fixed"], r["lost"],
                  *(round(r[k], 5) for k in ("mae_px", "mae_m", "one_px")),
                  round(delta, 5), int(target), int(trade))
    write("scores.csv", rows)
    write("gates.csv", gates)


if __name__ == "__main__":
    {"prepare": prepare, "predict": batch, "score": score}[sys.argv[1]]()
