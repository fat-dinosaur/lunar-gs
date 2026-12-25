"""Run the prespecified synthetic grid. With no arguments replay tracked records."""
import os

for var in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS", "VECLIB"):
    os.environ[var+"_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from argparse import ArgumentParser
import csv
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import torch

from worlds import N, Q, WORLDS, exact_scene, center_bound, require
from guard import BUDGETS, outer_sets, guarded
from guarded_gs import predict
from guarded_gs.inverse import box_bounds
from certified_patch import scan, shorten

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MID = (16, 16)


def sources():
    manifest = json.loads((ROOT/"06_实验与结果/replication/E011/freeze.json").read_bytes())
    chosen = {k: v for k, v in manifest.items() if k.startswith("05_") and k.endswith(".py")}
    require(len(chosen) == 6, "predictor source inventory")
    for k, digest in chosen.items():
        require(sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, k)
    return {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (HERE/"protocol.md", HERE/"worlds.py", HERE/"guard.py", HERE/"run.py")}


def matches(world, budget):
    return (max(map(abs, world.shifts128)) <= budget.shift128 and
            world.tv()*128 <= budget.tv128 and world.irradiance_error() <= budget.light)


def check_sets(world, pair, outer):
    lo, hi = pair
    missed_bins = 0
    for v in (0, 1):
        for j in range(N):
            x = world.box(v, j, common=True)
            missed_bins += int(np.count_nonzero((lo[v, :, j]*x.denominator > x.numerator) |
                                                 (hi[v, :, j]*x.denominator < x.numerator)))
    t = world.h*256
    missed_z = sum(not any(a <= t <= b for a, b in intervals)
                   for row in outer.rows for intervals in row)
    return missed_bins, missed_z


def metrics(z, c, y, h):
    require(np.isfinite(y).all() and y.shape == (N, N), "height map")
    require(((np.minimum(z, c) <= y) & (y <= np.maximum(z, c))).all(), "beyond proposal")
    initial = F(float(z[MID]))
    require((z == z[MID]).all(), "constant init required")
    counts = [(F(float(v)), int(n)) for v, n in zip(*np.unique(y, return_counts=True))]
    violations = sum(n for v, n in counts if not min(initial, h) <= v <= max(initial, h))
    differences = [(abs(v-h)-abs(initial-h), n) for v, n in counts]
    return dict(n=N*N, moved=sum(n for v, n in counts if v != initial),
                off_segment=violations, harmed=sum(n for d, n in differences if d > 0),
                worst_delta_m=str(max(d for d, n in differences)),
                mae_m=str(sum(abs(v-h)*n for v, n in counts)/(N*N)),
                proposal_center_m=str(F(float(c[MID]))), result_center_m=str(F(float(y[MID]))))


def records():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    metadata = dict(sources=sources(), scenes={}, prespecified={})
    rows = []
    for name, (world, alternative) in WORLDS.items():
        data = exact_scene(name)
        c = np.repeat(np.array(data["codes"], dtype=np.int32)[:, None, :], N, axis=1)
        original_bins = box_bounds(c)[1]
        original = scan(*original_bins, shift_m=("1/16", "1/16"))
        require(not original.empty and check_sets(alternative, original_bins, original) == (0, 0),
                "original explanation excluded")
        config = {}
        data["bounds"] = {}
        for mode, budget in BUDGETS.items():
            independent = center_bound(data["codes"], budget.D, budget.E)
            data["bounds"][mode] = independent
            outer, pair = outer_sets(c, budget)
            require(outer is not None, "unexpected rejection "+name+" "+mode)
            require(check_sets(alternative, pair, outer) == (0, 0), "lost alternative")
            inside = matches(world, budget)
            missed = check_sets(world, pair, outer)
            if inside:
                require(missed == (0, 0) and F(independent["w1"]) <= world.h,
                        "excluded a covered world")
            require(F(independent["w1"]) <= alternative.h, "bad analytic bound")
            if name in ("shift", "optics", "shade") and mode == "base":
                require(F(independent["w1"]) > world.h, "need independent exclusion")
            if name != "gray" and mode == "joint":
                require(F(independent["w1"]) > 0, "need positive certified step")
            config[mode] = outer, inside, missed
        config["original"] = (original, config["base"][1],
                              check_sets(world, original_bins, original))
        metadata["scenes"][name] = data
        for init in (world.h, F(0), F(1, 2), F(3, 4), F(1)):
            z = np.full((N, N), float(init))
            # Deliberately wrong authorization if the actual world is non-nominal.
            gs = predict(c, z, verified_nonempty=True)
            require(all(np.isfinite(x).all() for x in gs.values()), "original reported empty")
            if init == world.h:
                unverified = predict(c, z)
                require(all(np.array_equal(unverified[k], z) for k in ("guard", "loose", "single")),
                        "default authorization")
                require(np.array_equal(gs["proposal"], unverified["proposal"]), "proposal changed")
                require(np.array_equal(guarded(c, z, gs["proposal"], BUDGETS["joint"]), z),
                        "robust default")
            for mode, (outer, inside, missed) in config.items():
                lo, hi = outer.envelope_m()
                for kind, candidate in (("manual", np.full_like(z, 2.)), ("gs", gs["proposal"])):
                    y = shorten(outer, z, candidate, verified_nonempty=True)
                    if mode == "original" and kind == "gs":
                        require(np.array_equal(gs["guard"], y) and np.array_equal(gs["lower"], lo)
                                and np.array_equal(gs["upper"], hi), "predictor path")
                    if mode == "joint" and init == world.h:
                        require(np.array_equal(guarded(c, z, candidate, BUDGETS[mode],
                                                       verified_contract=True), y), "guard API")
                    row = dict(scene=name, init_m=str(init), method=mode, proposal=kind,
                               covered=int(inside), missed_bins=missed[0], missed_heights=missed[1],
                               lo_center_m=str(F(float(lo[MID]))),
                               hi_center_m=str(F(float(hi[MID]))),
                               **metrics(z, candidate, y, world.h))
                    if inside:
                        require(row["off_segment"] == row["harmed"] == 0, "covered harm")
                    if name == "gray":
                        require(row["moved"] == 0, "gray moved")
                    if name == "nominal" and init == 0 and mode == "joint":
                        metadata["prespecified"]["joint_nominal_zero_moves_"+kind] = row["moved"] > 0
                    if init == world.h and mode == "original":
                        print(name, kind, "proposal", float(candidate[MID]), "guard",
                              float(y[MID]), "harmed", row["harmed"], flush=True)
                    rows.append(row)
    require(len(rows) == 300, "incomplete grid")
    for kind in ("manual", "gs"):
        metadata["prespecified"]["original_harm_"+kind] = any(
            r["method"] == "original" and r["proposal"] == kind and
            r["init_m"] == "55/64" and r["harmed"] > 0 for r in rows)
    print(metadata["prespecified"])
    stream = StringIO()
    w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return {"actions.csv": stream.getvalue(),
            "worlds.json": json.dumps(metadata, sort_keys=True, indent=2)+"\n"}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    print(sys.version.split()[0], "numpy", np.__version__, "torch", torch.__version__, flush=True)
    for filename, content in records().items():
        p = HERE/filename
        if args.save:
            with p.open("x", encoding="utf-8", newline="\n") as out:
                out.write(content)
        require(p.read_text(encoding="utf-8") == content, "replay mismatch "+filename)
        print(filename, sha256(content.encode()).hexdigest())
