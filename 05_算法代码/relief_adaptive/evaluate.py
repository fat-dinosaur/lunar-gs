"""Verify the prediction commitment before creating any scoring targets."""
import sys
import numpy as np
from protocol import (HERE, NAMES, check, verify, committed, digest, read_json, read_table,
                      hashes, save_table, save_json, sources)


def score(pred, target, radius, margin=8):
    """No support-based removals. Signed depth bias follows predicted minus true."""
    inner = np.s_[margin:-margin, margin:-margin]
    err = (pred-target)[inner]
    east = err[:, 3:]-err[:, :-3]
    south = err[3:]-err[:-3]
    rim = (radius[inner] >= .90) & (radius[inner] <= 1.15)
    floor = radius[inner] <= .35
    check(rim.any() and floor.any(), "depth masks")
    def depth(z):
        return z[inner][rim].mean()-z[inner][floor].mean()
    truth = depth(target)
    value = depth(pred)
    return dict(local_m=np.abs(np.stack((east.ravel(), south.ravel()))).mean(),
                depth_m=abs(value-truth), mae_m=np.abs(err).mean(),
                depth_bias_m=value-truth, est_depth_m=value, true_depth_m=truth)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def confirmed(split, folder):
    pred = HERE/(split+"_predictions.csv")
    log = HERE/(split+"_run.json")
    commit = None
    if split == "blind":
        commit = committed(pred)
        check(commit == committed(log), "submit predictions and log together")
        check(commit != committed(HERE/"lock.json"), "distinct prediction commit")
    info = read_json(log)
    if split == "blind":
        check(info["freeze_commit"] == committed(HERE/"lock.json")
              and info["sources"] == sources(), "different sources")
    check(info["manifest_sha256"] == digest(pred) and info["threads"] == 1
          and info["device"] == "cpu", "run record")
    rows = read_table(pred)
    labels = {r["case"] for r in rows}
    check(len(rows) == len(labels) == info["n"] == (18 if split == "dev" else 108),
          "manifest size")
    for m in ("inputs", "arrays"):
        check(labels == {p.stem for p in (folder/m).glob("*.npz")}, "unpaired arrays")
    # All 108 submitted predictions must validate before loading the first truth.
    for row in rows:
        name = row["case"]+".npz"
        inp = load(folder/"inputs"/name)
        outputs = load(folder/"arrays"/name)
        check(tuple(inp) == NAMES, "bad input")
        check(np.array_equal(inp["init"], outputs["initial"]), "initial")
        check(set(row) == {"case", "seconds", *inp, *outputs}, "array list")
        check(all(row[k] == v for k, v in hashes(inp | outputs).items()), "array hash")
        check(np.all((outputs["weight"] >= 0) & (outputs["weight"] <= 1)), "weight")
        for method in ("gs", "inv"):
            for gate, weight in (("simple", "simple"), ("adaptive", "weight")):
                alt = outputs[gate+"_"+method]
                expected = outputs["initial"]+outputs[weight]*np.clip(
                    outputs[method]-outputs["initial"], -2.5, 2.5)
                check(np.array_equal(alt, expected), "invalid gate")
    return rows, info["methods"], commit


def selection(case, result, truth):
    inner = np.s_[8:-8, 8:-8]
    weight = result["weight"][inner]
    safe = result["safe"][inner]
    yes = weight > 0
    yield_groups = (("accepted", yes), ("rejected", ~yes),
                    ("supported", safe), ("unsupported", ~safe),
                    ("supported_rejected", safe & ~yes))
    for region, mask in yield_groups:
        errors = {m: np.abs((result[m]-truth)[inner][mask]) for m in (
            "initial", "gs", "inv", "adaptive_gs", "adaptive_inv")}
        # Use absolute-error totals. Empty groups contribute zero points.
        yield dict(case=case, region=region, pixels=int(mask.sum()),
                   **{m: v.sum() for m, v in errors.items()},
                   **{m+"_helps": int((errors[m] < errors["initial"]).sum())
                      for m in ("gs", "inv")})


def evaluate(split):
    folder = verify(split)
    rows, methods, commit = confirmed(split, folder)
    from synth import Terrain, X, Y, cases, inputs
    # Recreate the observations too, binding the scrambled IDs to the scored truth.
    by_name = {r["case"]: r for r in rows}
    for name, arrays in inputs(split):
        check(all(by_name[name][k] == v for k, v in hashes(arrays).items()), "input identity")
    scores, regions = [], []
    for label, factors in cases(split):
        terrain = Terrain(factors)
        truth = terrain.z(X, Y)
        radius = terrain.radius(X, Y)
        outputs = load(folder/"arrays"/(label+".npz"))
        patch = np.s_[8:-8, 8:-8]
        w = outputs["weight"][patch]
        for method in methods:
            scores.append(dict(case=label, **factors, method=method,
                               **score(outputs[method], truth, radius),
                               support=outputs["safe"][patch].mean(), weight=w.mean(),
                               accepted=(w > 0).mean(), simple=outputs["simple"][patch].mean(),
                               moved=(np.abs(outputs[method]-outputs["initial"])[patch] > 1.e-6).mean()))
        regions.extend(selection(label, outputs, truth))
    paths = [HERE/(split+suffix) for suffix in ("_scores.csv", "_regions.csv")]
    for p, table in zip(paths, (scores, regions)):
        save_table(p, table)
    save_json(HERE/(split+"_evaluation.json"), dict(prediction_commit=commit,
              verified=len(rows), outputs={p.name: digest(p) for p in paths}))
    print(split, len(scores), "scores and", len(regions), "regions verified", commit)


if __name__ == "__main__":
    evaluate(sys.argv[1])
