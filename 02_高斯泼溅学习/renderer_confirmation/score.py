"""Independent post-acceptance scorer. Never import the predictor or solver."""
import argparse
import csv
import io
import itertools
import json
from pathlib import Path

from common import (ARMS, CFG, N, STEPS, approval, encoded, image_record, load_index, locked,
                    np, parse, put, require, separate, sha, signature)
from analysis_e009 import METRICS, aggregate, block_summary, mean
from bundle import path_for, public_key, unpack
from custody import CONDITIONS, KINDS, generator, observe, records, terrain_for
from verify import verify


def ledger_from(private, index):
    ledger = parse(private/"ledger.json")
    require(signature(ledger) == index["private_commit"], "ledger commitment mismatch")
    seeds = ledger["seeds"]
    expected = {k: index[k] for k in ("study", "phase", "freeze", "public_key")}
    expected.update(seeds=seeds, rows=records(seeds, index["phase"]))
    require(encoded(ledger) == encoded(expected), "invalid custodian mapping")
    return ledger


def depth(z, rim, floor):
    return float(np.median(z[rim])-np.median(z[floor]))


def summarize_worlds(row):
    for k in KINDS:
        error = row["pred_"+k]-row["truth_"+k] if row["pred_"+k] is not None else None
        row["e_"+k] = error
        row["abs_"+k] = abs(error) if error is not None else None
    p, m, f = [row["e_"+k] for k in KINDS]
    row["L"] = abs(p-m) if None not in (p, m) else None
    row["paint"] = abs(m-f) if None not in (m, f) else None
    row["B"] = (abs(p)+abs(m)-row["L"])/2 if row["L"] is not None else None
    row["J"] = mean(row["abs_"+k] for k in KINDS)
    row["MAE"] = mean(row["mae_"+k] for k in KINDS)


def measure_cell(meta, scene, heads, grids):
    margin = CFG["margin"]
    area = np.zeros((N, N), dtype=bool)
    area[margin:-margin, margin:-margin] = True
    rim, floor = scene.regions()
    require(all(mask.any() and area[mask].all() for mask in (rim, floor)), "invalid masks")
    common = area.copy()
    for maps in grids.values():
        common &= np.isfinite(maps).all(axis=(0, 1))
    coverage = dict(coverage=float(common[area].mean()), rim=float(common[rim].mean()),
                    floor=float(common[floor].mean()))
    truth = {k: scene.ground(k).astype(float) for k in KINDS}
    require(all(np.isfinite(z).all() for z in truth.values()), "nonfinite reference")
    result, paired = {}, []
    for i, (r, t, a, h) in enumerate(ARMS):
        for q, step in enumerate(STEPS):
            row = meta | coverage | dict(renderer=r, T=t, A=a, H=h, step=step)
            for k in KINDS:
                z = grids[k][i, q].astype(float)
                valid = np.isfinite(z[area])
                audit = heads[k]["arms"][i]
                row.update({"status_"+k: audit["status"], "fit_ns_"+k: audit["fit_ns"],
                            "own_"+k: float(valid.mean()), "truth_"+k: depth(truth[k], rim, floor),
                            "pred_"+k: depth(z, rim, floor) if valid.all() else None,
                            "mae_"+k: float(abs(z[area]-truth[k][area]).mean())
                            if valid.all() else None})
            summarize_worlds(row)
            result[r, t, a, h, step] = row
    for t, a, h, step in itertools.product((0, 1), (0, 1), (0, 1), STEPS):
        pull, gs = [result[r, t, a, h, step] for r in ("pull", "gs")]
        delta = meta | coverage | dict(T=t, A=a, H=h, step=step)
        for key in METRICS:
            delta[key] = pull[key]-gs[key] if None not in (pull[key], gs[key]) else None
        idx = [ARMS.index((r, t, a, h)) for r in ("pull", "gs")]
        heights = np.stack([grids[k][idx, STEPS.index(step)][:, area] for k in KINDS]).astype(float)
        delta["rms"] = (float(np.sqrt(np.mean(np.square(heights[:, 0]-heights[:, 1]))))
                        if np.isfinite(heights).all() else None)
        paired.append(delta)
    return list(result.values()), paired, min(coverage.values()) == CFG["required_coverage"]


def csv_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def score(phase, repo, private, inbox, pred, input_release, accepted_root, out, authority=None):
    separate(private, inbox, pred, out)
    approval(phase, authority, "score", input_release=input_release, prediction_root=accepted_root)
    receipt = verify(phase, inbox, pred, input_release, accepted_root)
    index = load_index(inbox, phase, input_release)
    seal = parse(pred/"seal.json")
    require(signature(seal) == accepted_root, "changed prediction set")
    ledger = ledger_from(private, index)
    terrain, public = generator(repo), public_key(index)
    queue = {}
    for pos, (row, job, binding) in enumerate(zip(ledger["rows"], index["jobs"],
            seal["manifest"]["predictions"], strict=True)):
        require(row["id"] == job["id"] == binding[0] and job["job_sha"] == binding[1], "mapping")
        queue[tuple(row[x] for x in ("block", "angle", "diameter", "changed", "world"))] = (
            pos, row, job, binding[2])
    blocks, cells, deltas, resources = [], [], [], []
    for b, seed in enumerate(ledger["seeds"]):
        complete, primary = True, []
        for angle, diameter, changed in CONDITIONS:
            scene = terrain_for(terrain, seed, diameter)
            heads, grids = {}, {}
            meta = dict(block=b, angle=angle, diameter=diameter, changed=changed)
            for k in KINDS:
                pos, label, job, pack_sha = queue[b, angle, diameter, changed, k]
                raw = observe(terrain, scene, seed, label)
                require(image_record(label["id"], angle, raw) == job, "input regeneration mismatch")
                data = path_for(pred, job).read_bytes()
                require(sha(data) == pack_sha, "prediction replaced")
                heads[k], grids[k] = unpack(public, data, input_release, job, pos)
                resources.append(meta | dict(world=k, id=job["id"], job_sha=job["job_sha"],
                    pack_sha=pack_sha, start_sha=heads[k]["start_sha"], setup_ns=heads[k]["setup_ns"],
                    peak_bytes=heads[k]["peak_bytes"], position=pos, shard=heads[k]["shard"]))
            rows, pairs, ok = measure_cell(meta, scene, heads, grids)
            cells.extend(rows)
            deltas.extend(pairs)
            primary.extend(d for d in pairs if d["step"] == CFG["primary_step"])
            complete &= ok
        blocks.append(block_summary(b, primary, complete))
    summary = aggregate(phase, blocks) | dict(receipt=receipt)
    require(locked() == index["freeze"], "source changed during scoring")
    outputs = {"cells.csv": cells, "contrasts.csv": deltas, "blocks.csv": blocks,
               "jobs.csv": resources}
    summary["files"] = {}
    for name, rows in outputs.items():
        data = csv_bytes(rows)
        put(out/name, data)
        summary["files"][name] = dict(rows=len(rows), sha256=sha(data))
    put(out/"summary.json", encoded(summary))
    return dict(phase=phase, units=len(blocks), complete=summary["complete"],
                confirmation=summary["confirmation"], summary_sha=signature(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("development", "formal"))
    for k in ("repo", "private", "inbox", "pred", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--authority", type=Path)
    ap.add_argument("--input-release", required=True)
    ap.add_argument("--accepted-root", required=True)
    print(json.dumps(score(**vars(ap.parse_args())), indent=2))
