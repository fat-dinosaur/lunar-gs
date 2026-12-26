"""R115 release adapter. First seal independent values, then compare with replay grades."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import CHECK, LOCK, SOURCE, check, plain, prepare


def ledger(folder):
    stages = {}
    for label, expected in LOCK.items():
        if label != "freeze":
            data = plain(folder/(label+".json")).read_bytes()
            check(sha(data) == expected and data == (SOURCE/(label+".json")).read_bytes(), label)
            obj = json.loads(data)
            check(canonical(obj) == data and obj["id"] == "E026", label)
            stages[label] = obj
    stages_order = list(stages)
    for parent, child in zip(stages_order, stages_order[1:]):
        check(stages[child][parent] == LOCK[parent], parent)
    seed = bytes.fromhex(stages["reveal"]["master"])
    check(len(seed) == 32 and seed != bytes(range(32)), "split")
    check(stages["commitment"] == dict(id="E026", development=False, freeze=LOCK["freeze"],
                                        master=sha(b"E026/seed/v1\0"+seed)), "commitment")
    for label in ("input", "prediction"):
        check(list(stages[label]["files"]) == [f"{i:04d}" for i in range(768)], label)
    return stages["input"]["files"], stages["prediction"]["files"]


def stream(folder):
    inputs, predictions = ledger(folder)
    work = plain(folder/"work")
    for sub in ("in", "out"):
        check({f.name for f in plain(work/sub).iterdir()} == {k+".bin" for k in inputs}, sub)
    index = json.loads(plain(folder/"r115_index.json").read_bytes())
    check(set(index) == set(inputs), "truth ledger")
    with plain(folder/"r115_truth.bin").open("rb") as f:
        for k, expected in inputs.items():
            src = plain(work/"in"/(k+".bin")).read_bytes()
            dst = plain(work/"out"/(k+".bin")).read_bytes()
            check(sha(src) == expected and sha(dst) == predictions[k], "receipt "+k)
            y, zeta = np.frombuffer(src, "<f8").reshape(2, 65, 65)
            pin, group, family, regime, signed = index[k]
            x = f.read(4225*8)
            check(pin == expected and sha(x) == signed and np.isfinite(zeta).all(), "pair "+k)
            ref = np.frombuffer(x, "<f8").reshape(65, 65)
            yield k, group, dict(x=ref, y=y, zeta=zeta, family=family, regime=regime), dst
        check(not f.read(1), "trailing truth bytes")


def ordered(rows, header):
    """Restore the registered order after loading canonical JSON with sorted keys."""
    names = header.split()
    check(all(set(r) == set(names) for r in rows), "CSV columns")
    return table([{k: row[k] for k in names} for row in rows])


def evidence(folder, own, extra, support, endpoint, save):
    s = own["summary"]
    check(sha(canonical(own)) == extra["independent_sha256"], "independent receipt")
    brief = dict(pins=LOCK, checker=CHECK, diagnostics=extra,
                 truth_index_sha256=sha((folder/"r115_index.json").read_bytes()),
                 **{k: s[k] for k in ("votes", "pairs", "failures", "upper", "sign", "passed", "relief")})
    scenes = [{k: r[k] for k in ("case", "group", "family", "regime", "action", "useful", "central",
                                  "shape", "worse", "gap", "strict", "lossy", "lo", "hi")}
              for r in own["scenes"] if r["method"] == "full"]
    groups = ordered(support, "group useful central shape joint n_joint same_group lossy "
                     "useful_families central_families shape_families")
    ends = ordered(endpoint, "method regime n action worse useful protected_gap unprotected_excess")
    for name, b in (("result.json", pretty(brief)), ("support.csv", groups),
                    ("endpoints.csv", ends), ("full.csv", table(scenes))):
        emit(HERE/name, b, save)
    print("independent", extra, s["sign"], s["passed"], flush=True)


def original(folder):
    ledger(folder)
    scores = plain(folder/"scores")
    files = {n: plain(scores/n).read_bytes()
             for n in ("scenes.csv", "weights.csv", "summary.json", "trials.csv")}
    receipt = dict(id="E026", prediction=LOCK["prediction"], files={k: sha(b) for k, b in files.items()})
    check(canonical(receipt) == plain(scores/"receipt.json").read_bytes(), "score receipt")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--repeat")
    args = parser.parse_args()
    folder, _ = prepare(args.tag)
    import numpy as np
    from batch import canonical, compare, emit, pretty, run, sha, table
    cache = folder/"r115_independent.json"
    if not args.compare:
        check(not args.repeat, "repeat is for --compare")
        bundle = run(stream(folder), False)
        emit(cache, canonical(bundle), True)
        evidence(folder, *bundle, args.save)
    else:
        bundle = json.loads(plain(cache).read_bytes())
        evidence(folder, *bundle, False)
        grade = original(folder)
        if args.repeat:
            import re
            check(re.fullmatch("[a-z0-9]{1,16}", args.repeat), "repeat label")
            other = plain(folder.with_name("r115-e026-"+args.repeat))
            check(folder != other and grade == original(other), "repeat scores differ")
            for sub in ("in", "out"):
                for i in range(768):
                    rel = f"work/{sub}/{i:04d}.bin"
                    check(plain(folder/rel).read_bytes() == plain(other/rel).read_bytes(), "repeat "+rel)
            print("repeat inputs, predictions and grades identical")
        assessment = compare(bundle[0], grade)
        emit(HERE/"comparison.json", pretty(assessment), args.save)
        print(assessment["reference_sha256"], "mismatches", len(assessment["failures"]))
        check(not assessment["failures"], "recorded mismatches")
