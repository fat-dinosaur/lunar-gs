"""Offline replay of the final E011 scorecard, distinct from full predictor replay."""
import csv
from pathlib import Path

from contract11 import (HERE, ROOT, COUNT, GROUPS, EXPERIMENT, N, OUTPUTS, checked,
                        code, encode, json_at, require, resume, roster, sha)
from generate11 import LEVELS, derive, generate
from score11 import METHODS, summarize, tab

REC = HERE.parents[1]/"records/E011"
INPUT = "be1e0b62ac0721e40e3d06fd6f0923ad62ea92fd5681c5814d198759ed5bec3f"
PRED = "cdc5e72961120f3e66917d81281a2f3087f79d8f4e604785a7c3dec517dbd17c"
SUMMARY = "1c216b6227dac88f35e3cd6baff83d0e49c1674f64c2d9e6ff753c652a9bde7a"
DRAW = "53dd1f16ef21b2739cf4d1e6fa14776d01f0671dccb2bbfa0d070df044131e3e"


def role_ids(master, n):
    return ["texture-"+str(int(derive(master, "group/%d"%g),16)) for g in range(n)]


def inspect(cfg, *, regenerate):
    lock = code()
    meta = json_at(REC/"summary.json", SUMMARY)
    pins = meta["files"]
    seed = checked(REC/"seed.hex", pins["seed.hex"])
    master = bytes.fromhex(seed.decode("ascii"))
    require(cfg["roles"]==dict(development=role_ids(bytes(range(32)),1),
                               evaluation=role_ids(master,GROUPS)), "stream labels")
    draw = json_at(HERE/"commitment.json", DRAW)
    require(draw==dict(id=EXPERIMENT, code=lock, seed_commitment=sha(master)), "seed")
    inp = json_at(HERE/"input.json", INPUT)
    pred = json_at(HERE/"prediction.json", PRED)
    require(inp["seed_commitment"]==sha(master) and inp["constructed_nonempty"] is True
            and all(x["phase"]=="formal" and x["code"]==lock and x["id"]==EXPERIMENT
                    for x in (inp,pred,meta)), "identity")
    require(pred["inputs_sha256"]==meta["inputs_sha256"]==INPUT and
            pred["order"]==list(OUTPUTS) and meta["predictions_sha256"]==PRED, "release")
    keys = {(g,c):derive(master,f"id/{g}/{c}")[:32] for g in range(GROUPS) for c in LEVELS}
    require(roster(inp["inputs"],COUNT)==roster(pred["predictions"],COUNT)==sorted(keys.values()),
            "key mismatch")
    for g in range(GROUPS):
        for table in (inp["inputs"],pred["predictions"]):
            require(table[keys[g,"up"]]==table[keys[g,"down"]], "periodic twins")
        if regenerate:
            for key,raw,scene,*_ in generate(master,g):
                require(keys[g,scene]==key and sha(raw)==inp["inputs"][key],"image replay")
    trial = checked(REC/"trials.csv",pins["trials.csv"])
    original = list(csv.DictReader(trial.decode("utf8").splitlines()))
    rows = []
    for row in original:
        data = dict(row)
        for name in ("group","changed","harmed","d0_128","d1_128"):
            data[name] = int(row[name])
        for name in ("mae_m","mse_m2","depth_error_m","max_harm_m"):
            data[name] = float(row[name])
        require(keys[data["group"],row["scene"]]==row["key"],"wrong labels")
        require(0<=data["harmed"]<=data["changed"]<=N*N, "action count")
        if row["method"] in ("loose","single","guard"):
            require(data["harmed"]==data["max_harm_m"]==0, "protected harm")
        rows.append(data)
    require(len(rows)==len(METHODS)*COUNT and tab(rows)==trial, "trial encoding")
    require({(r["group"],r["scene"],r["method"]) for r in rows}==
            {(g,c,m) for g,c in keys for m in METHODS}, "complete panel")
    groups,tests,agg = summarize(rows,GROUPS)
    files = {"seed.hex":seed, "trials.csv":trial, "tests.csv":tab(groups),"aggregate.csv":tab(agg)}
    for name,raw in files.items():
        require(raw==checked(REC/name,pins[name]),"table replay")
    result = dict(id=EXPERIMENT,phase="formal",code=lock,inputs_sha256=INPUT,
                  predictions_sha256=PRED,tests=tests,protected_checks=meta["protected_checks"],
                  files={n:sha(raw) for n,raw in files.items()},worlds=COUNT,
                  groups=GROUPS,cells=N*N*COUNT,promote=all(t["reject"] for t in tests.values()))
    require(encode(result)==encode(meta), "scorecard")
    return rows,result,files


def replay(cfg, target):
    from lunargs.records import verify_record
    verify_record(REC)
    rows,result,files = inspect(cfg,regenerate=True)
    for name,raw in files.items():
        resume(target/name,raw)
    resume(target/"summary.json",encode(result))
    print("512 inputs regenerated. Test decisions and aggregate recomputed from sealed scene scores.")
    print("See records/E011/README.md for full re-training and cell-level checks.")
    return rows,result
