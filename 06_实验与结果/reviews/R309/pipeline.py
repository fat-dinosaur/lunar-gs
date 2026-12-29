"""R309. Four process entry points keep estimators separate from labels."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from transfer import ARMS, CROP, choose

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R309"
GROUPS = {"dev6": 6, "dev8": 8}


def inputs():
    sys.path.insert(0, str(HERE.parent))
    try:
        from R273.scene import generator as a
        from R286.challenge import generator as b
    finally:
        sys.path.pop(0)
    for group, n in GROUPS.items():
        for i in range(n):
            if group == "dev6":
                x, truth = a.render(i)
                cam = dict(f=a.F, b=a.B, cx=a.CX, cy=a.CY)
            else:
                x, cam, truth = b.render(i)
            yield group, i, x, cam, truth


def digest(arrays):
    h = hashlib.sha256()
    for k, a in sorted(arrays.items()):
        h.update(k.encode("ascii") + b"\0")
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def save(name, records):
    path = CACHE / name
    path.write_text(json.dumps(records, sort_keys=True, indent=2)+"\n", encoding="ascii")
    if (HERE / name).exists():
        assert records == json.loads((HERE / name).read_text())


def load(name):
    data = json.loads((CACHE / name).read_text())
    if (HERE / name).exists():
        assert data == json.loads((HERE / name).read_text())
    return data


def write(name, rows):
    path = CACHE / name
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                        for k, v in r.items()})
    if (HERE / name).exists():
        assert (HERE / name).read_text() == path.read_text()


def prepare():
    for group, i, x, cam, _ in inputs():
        root = CACHE / "input" / group
        root.mkdir(parents=True, exist_ok=True)
        np.savez(root / f"{i}.npz", images=x, **cam)


def donors():
    sys.path.insert(0, str(HERE.parent))
    try:
        from R285 import stereo
        from R286 import solver
    finally:
        sys.path.pop(0)
    assert not any(k.endswith(".generator") for k in sys.modules)
    logs, timings = {}, {}
    for group, n in GROUPS.items():
        root = CACHE / "donors" / group
        root.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            with np.load(CACHE / "input" / group / f"{i}.npz", allow_pickle=False) as f:
                arr = dict(f)
            x = arr["images"]
            cam = solver.Camera(**{k: float(arr[k]) for k in ("f", "b", "cx", "cy")})
            x.setflags(write=False)
            results = {}
            functions = dict(seed=lambda: stereo.winner(stereo.image_costs(x).mean(0), x[0]),
                             reverse=lambda: stereo.predict(x),
                             witness=lambda: solver.solve(x, cam).disparity,
                             panel=lambda: solver.solve(x, cam, "panel").disparity)
            for name, fn in functions.items():
                t = perf_counter()
                results[name] = fn()
                timings.setdefault(name, []).append(perf_counter()-t)
            logs[f"{group}/{i}"] = digest({**arr, **results})
            np.savez(root / f"{i}.npz", **results)
    save("donors.json", logs)
    print("donor mean s", {k: round(np.mean(t), 6) for k, t in timings.items()})


def constrained(donor, choice):
    assert np.isfinite(choice).all() and choice.shape == donor.shape
    d = donor[CROP]
    inside = np.zeros_like(d, bool)
    inside |= choice[CROP] == d
    for axis in (0, 1):
        a, b, c = (v.swapaxes(0, axis) for v in (d, choice[CROP], inside))
        c[1:] |= b[1:] == a[:-1]
        c[:-1] |= b[:-1] == a[1:]
    keep = np.ones_like(donor, bool)
    keep[CROP] = False
    assert inside.all() and np.array_equal(donor[keep], choice[keep])


def predict():
    assert not any(k.endswith(".generator") for k in sys.modules)
    seals = load("donors.json")
    logs, timing = {}, {}
    for group, n in GROUPS.items():
        (CACHE / group).mkdir(exist_ok=True)
        (CACHE / "panel" / group).mkdir(exist_ok=True, parents=True)
        for i in range(n):
            filename = f"{i}.npz"
            with np.load(CACHE / "input" / group / filename, allow_pickle=False) as f:
                data = dict(f)
            with np.load(CACHE / "donors" / group / filename, allow_pickle=False) as archive:
                base = dict(archive)
            k = f"{group}/{i}"
            assert seals.pop(k) == digest({**data, **base})
            x, w, p = data["images"], base["witness"], base.pop("panel")
            for a in (x, w, p):
                a.setflags(write=False)
            results = dict(base)
            for arm in ARMS:
                t = perf_counter()
                results[arm] = choose(x, w, arm)
                timing.setdefault(arm, []).append(perf_counter()-t)
                constrained(w, results[arm])
            # Separate support; never combined with a witness label at selection.
            panel = dict(panel=p, pure=choose(x, p))
            constrained(p, panel["pure"])
            np.savez(CACHE / group / filename, **results)
            np.savez(CACHE / "panel" / group / filename, **panel)
            logs[k] = digest({**results, **panel})
    assert not seals
    save("predictions.json", logs)
    print("readout mean s", {k: round(np.mean(t), 6) for k, t in timing.items()})


def oracle(d, t):
    # For accounting only. No call in prediction.
    h, w = d.shape
    y, x = np.indices((h, w))
    z = np.stack([d, d[(y-1).clip(0), x], d[(y+1).clip(max=h-1), x],
                  d[y, (x-1).clip(0)], d[y, (x+1).clip(max=w-1)]])
    return z[abs(z-t).argmin(0), y, x]


def summarize(group, scene, items):
    data = {k: np.stack([r[k] for r in items]) for k in items[0]}
    true, one, fb = (data.pop(k) for k in ("truth", "one", "fb"))
    old = abs(data["seed"]-true)
    initial, fine = old > 1, old <= .5
    w_bad = abs(data["witness"]-true) > 1
    for arm, d in data.items():
        error = abs(d-true)
        zerr = abs(fb/d-fb/true)
        bad = error > 1
        source = ("panel" if arm in ("panel", "pure", "oracle_panel")
                  else "seed" if arm in ("seed", "oracle_seed") else "witness")
        donor = data[source]
        eligible = abs(data["oracle_"+source]-true) <= 1
        before = abs(donor-true) > 1
        fixed, lost = (initial & ~bad).sum(), (~initial & bad).sum()
        assert bad.sum() == initial.sum()-fixed+lost
        constrained_arm = arm != "reverse"
        if constrained_arm:
            assert np.all(eligible | bad)
        yield dict(group=group, scene=scene, arm=arm, n=true.size, bad=bad.sum(),
                   fixed=fixed, lost=lost, fine_n=fine.sum(), fine_px=error[fine].mean(),
                   mae_px=error.mean(), mae_m=zerr.mean(), one_n=one.sum(),
                   one_bad=(one & bad).sum(), one_px=error[one].mean() if one.any() else None,
                   w_fixed=(w_bad & ~bad).sum(), w_lost=(~w_bad & bad).sum(),
                   fine_bad=(fine & bad).sum(), fine_lost=(fine & (error > .5)).sum(),
                   source=source if constrained_arm else None,
                   changed=(d != donor).sum() if constrained_arm else None,
                   near=(d > donor).sum() if constrained_arm else None,
                   available_bad=(before & eligible).sum() if constrained_arm else None,
                   missed=(before & eligible & bad).sum() if constrained_arm else None,
                   one_fixed=(one & before & ~bad).sum() if constrained_arm else None,
                   one_lost=(one & ~before & bad).sum() if constrained_arm else None,
                   unavoidable=(~eligible).sum() if constrained_arm else None,
                   one_missed=(one & before & eligible & bad).sum() if constrained_arm else None)


def score():
    donors_hash, seals = load("donors.json"), load("predictions.json")
    groups = {k: [] for k in GROUPS}
    rows, gates = [], []
    for group, i, images, cam, truth in inputs():
        file = f"{i}.npz"
        k = f"{group}/{i}"
        with np.load(CACHE / group / file) as a, np.load(CACHE / "panel" / group / file) as p:
            result = {**dict(a), **dict(p)}
        assert digest(result) == seals.pop(k)
        assert donors_hash.pop(k) == digest(dict(images=images, **cam,
            **{name: result[name] for name in ("witness", "seed", "reverse", "panel")}))
        item = {key: val[CROP] for key, val in result.items()}
        item.update(truth=truth["disparity"][CROP], one=truth["visible"].sum(0)[CROP] == 1,
                    fb=np.full((48, 68), cam["f"]*cam["b"]))
        for name in ("witness", "seed", "panel"):
            item["oracle_"+name] = oracle(item[name], item["truth"])
        rows.extend(summarize(group, i, [item]))
        groups[group].append(item)
    assert not seals and not donors_hash
    for group, items in groups.items():
        tbl = {r["arm"]: r for r in summarize(group, "pooled", items)}
        rows.extend(tbl.values())
        seed, w, rev, pt = (tbl[k] for k in ("seed", "witness", "reverse", "point"))
        for arm in ARMS:
            r = tbl[arm]
            protect = r["fine_px"] - seed["fine_px"] <= .02
            correct = all(r[k] <= rev[k] for k in ("bad", "one_px", "one_bad"))
            transfer = protect and all(r[k] < w[k] for k in ("bad", "one_px", "one_bad"))
            integrated = (r["one_px"] <= .95*pt["one_px"] and r["bad"] <= pt["bad"]
                          and r["fine_px"] <= pt["fine_px"])
            gates.append(dict(group=group, arm=arm, delta_fine=r["fine_px"]-seed["fine_px"],
                              protect=int(protect), stricter=int(r["fine_px"] <= w["fine_px"]),
                              correction=int(correct), joint=int(correct and protect),
                              transfer=int(transfer), integration=int(integrated) if arm == "main" else None,
                              rival_goal=int(r["one_bad"] < w["one_bad"] and
                                             r["fine_bad"] <= w["fine_bad"]) if arm == "rival" else None))
    write("scores.csv", rows)
    write("gates.csv", gates)
    for r in gates:
        print(r["group"], r["arm"], round(r["delta_fine"], 5), r["joint"], r["transfer"])


if __name__ == "__main__":
    {"prepare": prepare, "donors": donors, "predict": predict, "score": score}[sys.argv[1]]()
    try:
        from psutil import Process
        print("peak working set MiB", Process().memory_info().peak_wset / 2**20)
    except (ImportError, AttributeError):
        pass
