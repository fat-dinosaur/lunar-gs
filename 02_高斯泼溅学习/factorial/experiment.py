"""Blocked development only. Each run fits exactly one permitted terrain."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform

from solver import (GSD, HERE, OLD, PULL_PIN, STEPS, TERRAIN_PIN, Scene, digest, frozen,
                    np, torch)
import scipy

SEEDS = (3, 9)
BLOCKS = tuple(itertools.product((4, 16), (8, 12), (0, 1)))
WORLDS = "PMF"
BINARY = (0, 1)
CONFIGS = sorted(set((t, a, h, 1, 1) for t, a, h in itertools.product(BINARY, repeat=3))
                 | set((t, 0, 1, w, q) for t, w, q in itertools.product(BINARY, repeat=3)))
ARMS = tuple((r, *cfg) for cfg in CONFIGS for r in ("pull", "gs")) + tuple(
    ("none", 1, a, h, 1, 1) for a, h in itertools.product(BINARY, repeat=2))
FIELDS = ("renderer", "T", "A", "H", "W", "Q")
LOCK = HERE/"lock.json"


def snapshot():
    assert digest(OLD) == PULL_PIN
    return dict(files={name: digest(HERE/name) for name in
                       ("plan.md", "solver.py", "experiment.py", "tests.py", "analysis.py")},
                pull=PULL_PIN, terrain=TERRAIN_PIN, numpy=np.__version__, scipy=scipy.__version__,
                python=platform.python_version(), torch=str(torch.__version__),
                threads_per_worker=torch.get_num_threads(), steps=list(STEPS), arms=len(ARMS))


def check():
    if snapshot() != json.loads(LOCK.read_text(encoding="utf-8")):
        raise RuntimeError("locked inputs changed")


def array_id(*values):
    h = hashlib.sha256()
    for value in values:
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def infer(frames, angle):
    cfg = Scene(frames, angle)
    pin = array_id(cfg.z0, cfg.c0)
    out = {}
    for arm in ARMS:
        solutions = cfg.fit(*arm)
        for step, height in solutions.items():
            out[(arm, step)] = height
    if pin != array_id(cfg.z0, cfg.c0):
        raise RuntimeError("mutated start")
    for step, a in itertools.product(STEPS, BINARY):
        if not np.array_equal(out[(("none", 1, a, 0, 1, 1), step)], cfg.z0.numpy()*GSD):
            raise RuntimeError("negative control failure")
    return out, pin


def one_block(terrain, seed, angle, diameter, changed):
    if seed not in SEEDS:
        raise ValueError("development only")
    world = terrain.Terrain.make(seed, diameter, n=64, gsd_m=GSD)
    changed_sun = (4., 8.) if changed else (0., 0.)
    outputs, inputs, starts = {}, [], []
    for kind in WORLDS:
        _, noisy = world.observe(kind, (-angle, angle), noise_seed=(seed << 8)+diameter,
                                 sun_offsets_deg=((0., 0.), changed_sun))
        pair = noisy.astype("<f4")
        outputs[kind], pin = infer(pair, angle)
        starts.append(pin)
        inputs.append(pair)
    truth = {k: world.ground(k) for k in WORLDS}
    rim, floor = world.regions()
    area = np.zeros((64, 64), dtype=bool)
    area[8:-8, 8:-8] = True
    common = area.copy()
    for all_heights in outputs.values():
        for z in all_heights.values():
            common &= np.isfinite(z)
    for mask in (area, rim, floor):
        if not common[mask].all():
            raise ArithmeticError("missing support")
    meta = dict(seed=seed, angle=angle, diameter_m=diameter, changed=changed, inputs=array_id(*inputs),
                starts=hashlib.sha256("".join(starts).encode()).hexdigest(),
                coverage=common[area].mean(), rim=common[rim].mean(), floor=common[floor].mean())
    for arm, step in itertools.product(ARMS, STEPS):
        row = meta | dict(zip(FIELDS, arm, strict=True)) | dict(step=step)
        maps = []
        for k in WORLDS:
            z = outputs[k][arm, step].astype(float)
            maps.append(z[area])
            row["own_"+k] = float(np.isfinite(z[area]).mean())
            row["truth_"+k] = world.measure(np.where(common, truth[k], np.nan))
            row["pred_"+k] = world.measure(np.where(common, z, np.nan))
            row["mae_"+k] = float(abs(z-truth[k])[common].mean())
        row["heights"] = array_id(*maps)
        if arm[0] == "gs":
            partner = ("pull", *arm[1:])
            other = [outputs[k][partner, step][area] for k in WORLDS]
            row["rms"] = float(np.sqrt(np.mean((np.array(maps)-np.array(other))**2)))
        else:
            row["rms"] = ""
        yield row


def write(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(seed, repo):
    check()
    if seed not in SEEDS:
        raise ValueError("development only")
    terrain = frozen(repo/"05_算法代码/src/lunargs/terrain.py", TERRAIN_PIN, "factorial_terrain")
    path = HERE/f"cells{seed}.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = []
    per = len(ARMS)*len(STEPS)
    assert len(rows)%per == 0 and len(rows) <= len(BLOCKS)*per
    for block in BLOCKS[len(rows)//per:]:
        print("start", seed, block, flush=True)
        try:
            rows.extend(list(one_block(terrain, seed, *block)))
            check()
            write(path.name, rows)
        except Exception as error:
            note = dict(block=block, exception=type(error).__name__)
            with (HERE/f"failure{seed}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(note)+"\n")
            raise
    print("complete", seed, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", choices=SEEDS, type=int)
    p.add_argument("--repo", type=Path, default=HERE.parents[1])
    args = p.parse_args()
    run(args.seed, args.repo)
