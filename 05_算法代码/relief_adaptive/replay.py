"""Read-only verification on a clean checkout. Prediction hashes before truth."""
import argparse
import torch

from protocol import (HERE, check, read_json, read_table, digest, hashes, sources,
                      committed)
from relief_adaptive.adaptive import compare
from evaluate import score, selection
from synth import Terrain, X, Y, inputs, cases


def replay(split, full):
    check(sources() == read_json(HERE/"lock.json"), "source change")
    manifest = HERE/(split+"_predictions.csv")
    record = read_json(HERE/(split+"_run.json"))
    evaluation = read_json(HERE/(split+"_evaluation.json"))
    if split == "blind":
        check(record["sources"] == sources(), "freeze")
        check(record["freeze_commit"] == committed(HERE/"lock.json"), "freeze ancestry")
        check(evaluation["prediction_commit"] == committed(manifest), "prediction ancestry")
    check(record["manifest_sha256"] == digest(manifest), "prediction integrity")
    for filename, expected in evaluation["outputs"].items():
        check(digest(HERE/filename) == expected, "evaluation integrity")
    rows = {r["case"]:r for r in read_table(manifest)}
    official = {(r["case"], r["method"]): r for r in read_table(HERE/(split+"_scores.csv"))}
    audit = {(r["case"], r["region"]): r for r in read_table(HERE/(split+"_regions.csv"))}
    regenerated = {}
    for case, args in inputs(split):
        check(all(rows[case][k] == v for k, v in hashes(args).items()), "input")
        if full or case == record["repeat"]:
            output = compare(*args.values())
            check(all(rows[case][k] == v for k, v in hashes(output).items()), "replay")
            regenerated[case] = output
    check(len(regenerated) == (record["n"] if full else 1), "replay count")
    for case, cond in cases(split):
        if case not in regenerated:
            continue
        terrain = Terrain(cond)
        truth, radius = terrain.z(X, Y), terrain.radius(X, Y)
        pred = regenerated[case]
        for m in record["methods"]:
            values = score(pred[m], truth, radius)
            check(all(float(official[case, m][key]) == value
                      for key, value in values.items()), "score mismatch")
        for row in selection(case, pred, truth):
            expected = audit[case, row["region"]]
            for key in row.keys()-{"case", "region"}:
                check(float(expected[key]) == row[key], "selection mismatch")
    print(split, "verified inputs", len(rows), "repeated cases", len(regenerated))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--all", action="store_true", help="refit every case")
    torch.set_num_threads(1)
    args = cli.parse_args()
    for split in ("dev", "blind"):
        replay(split, args.all)
