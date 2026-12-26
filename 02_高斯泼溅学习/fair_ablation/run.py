"""Score all predefined controls on the two permitted development terrains."""
import csv
import hashlib
import itertools
import json
import sys
from control import HERE, PINS, GSD, STEPS, digest, infer, load, np, scipy, torch

KINDS = "PMF"


def save(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def cell(cur, terrain, seed, angle, diameter, changed):
    assert seed in (3, 9)
    world = terrain.Terrain.make(seed, diameter)
    offsets = ((0, 0), (4, 8) if changed else (0, 0))
    predictions, data_hash = {}, hashlib.sha256()
    for kind in KINDS:
        _, obs = world.observe(kind, (-angle, angle), noise_seed=(seed << 8)+diameter,
                               sun_offsets_deg=offsets)
        data = np.ascontiguousarray(obs, dtype="<f4")
        data_hash.update(data.tobytes())
        predictions[kind] = infer(cur, data, [-angle, angle])
    domain = np.zeros((64, 64), bool)
    domain[8:-8, 8:-8] = True
    common = domain.copy()
    for methods in predictions.values():
        for z in methods.values():
            common &= np.isfinite(z)
    rim, floor = world.regions()
    coverage = [float(common[v].mean()) for v in (domain, rim, floor)]
    support = min(coverage[1:]) >= .75
    base = dict(seed=seed, angle=angle, diameter=diameter, changed=int(changed),
                coverage=coverage[0], rim=coverage[1], floor=coverage[2],
                status="ok" if support else "insufficient", inputs=data_hash.hexdigest())
    truth = {k: world.ground(k) for k in KINDS}
    for name in predictions["P"]:
        row = base | dict(method=name)
        for kind in KINDS:
            z = predictions[kind][name].astype(float)
            h = truth[kind]
            row["coverage_"+kind] = float(np.isfinite(z[domain]).mean())
            row["truth_"+kind], row["pred_"+kind] = (
                world.measure(np.where(common, a, np.nan)) for a in (h, z))
            row["e_"+kind] = row["pred_"+kind]-row["truth_"+kind]
            row["mae_"+kind] = float(abs(z-h)[common].mean()) if common.any() else None
        if support:
            row["loss"] = abs(row["e_P"]-row["e_M"])
            row["paint"] = abs(row["e_M"]-row["e_F"])
            row["mae"] = float(np.mean([row["mae_"+k] for k in KINDS]))
        else:
            row["loss"] = row["paint"] = row["mae"] = None
        yield row


def summary(rows):
    for seed in (3, 9):
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["seed"] == seed and r["method"] == method]
            assert len(group) == 8
            values = {k: np.mean([abs(r[k]) for r in group]) for k in
                      ("loss", "e_P", "e_M", "e_F", "paint", "mae", "mae_P", "mae_M", "mae_F")}
            yield dict(seed=seed, method=method, **values)


def main():
    cur, terrain = load()
    rows = []
    for args in itertools.product((3, 9), (4, 16), (8, 12), (False, True)):
        print("begin", args, flush=True)
        rows.extend(cell(cur, terrain, *args))
        save("cells.csv", rows)
    assert len(rows) == 160
    if not all(row["status"] == "ok" for row in rows):
        raise ArithmeticError("insufficient support, cells retained")
    save("means.csv", list(summary(rows)))
    load()
    files = ("design.md", "control.py", "run.py", "cells.csv", "means.csv")
    record = dict(dependencies=PINS, files={f: digest(HERE/f) for f in files}, steps=STEPS,
                  gsd=GSD, device="cpu", threads=torch.get_num_threads(), numpy=np.__version__,
                  python=sys.version.split()[0], scipy=scipy.__version__, torch=str(torch.__version__))
    (HERE/"record.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
