"""E024 post-freeze offline archive. Refit all anonymous cases before publishing any comparison."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2]/"05_算法代码/src")]
import custodian24 as owner
import score24
from lunargs import records
from paired_batch.public import directory, encode, inventory, read, require, sha
from predict24 import LIMIT, put

# Source keys are the five untouched E024 scores. Destination follows archive19.
OUTPUT = {"trials.csv": "scenes.csv", "groups.csv": "trials.csv",
          "propagation.csv": "propagation.csv", "summary.json": "summary.json",
          "manifest.json": "receipt.json"}
STANDARD = ("summary.json", "trials.csv", "manifest.json")


def ids(master, count):
    """Exactly the E016/E019 relief stream. Eight counterfactuals share one ID."""
    tag = b"E016/paired_relief/v1/relief/"
    return ["texture-"+str(int.from_bytes(sha256(
            tag+i.to_bytes(8, "big")+master[16:]).digest(), "big")) for i in range(count)]


def nameplate():
    """Construct the retrospective index only after public disclosure."""
    raw = json.loads(read(HERE/"reveal.json", LIMIT))["seed_hex"]
    master = bytes.fromhex(raw)
    require(len(master) == 32 and master.hex() == raw and master != owner.DEV, "disclosure")
    roles = dict(development=ids(owner.DEV, 4), evaluation=ids(master, 64))
    records.check_roles(roles)
    return dict(id="E024", kind="simulation", version=1, unit="counterfactual group",
                record_type="retrospective index of precommitted code and protocol",
                registration="06_实验与结果/protocols/E024_实施.md", roles=roles,
                groups=64, scenes=512, joint_min=48, joint_vs_soft_min=8, joint_vs_shift_fixed_min=4)


def _record(record, cfg):
    inventory(directory(record), STANDARD)
    require(encode(records.config("E024")) == encode(cfg), "archived index")
    # The generic verifier follows manifest input paths. Allow public repo files only.
    for rel in records.read_json(record/"manifest.json")["inputs"]:
        p = Path(rel)
        require(p.parts and not p.anchor and ".." not in p.parts
                and p.parts[0].casefold() not in ("local", ".git"), "nonpublic record input")
        directory(records.ROOT/p.parent)
    evidence = records.verify_record(record)
    require(evidence["rows"] == cfg["groups"], "record must count groups")
    return evidence


def _predict(work, job):
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    for op in ("predict", "seal", "verify"):
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-u", "code/predict24.py", job, op],
                       check=True, cwd=work, env=env)
    return read(work/"prediction.json", LIMIT)


def _refit(root, master, input_bytes, prediction, *, dev):
    """Rebuild the batch, predict in a new empty workspace and run the frozen owner audit."""
    meta = owner.generate(master, root, dev, approved=not dev)
    require(encode(meta) == input_bytes, "regenerated input")
    if dev:
        put(root/"freeze.json", owner.lock(True))
        put(root/"input.json", input_bytes)
    require(_predict(root/"work", meta["job"]) == prediction, "prediction replay")
    rows = score24.evaluate(root, sha(prediction), dev)
    trials, groups, propagation, summary = rows
    n = 4 if dev else 64
    require(len(groups) == n and len(propagation) == 8*n and len(trials) == 32*n
            and summary["hard_gate"] is True
            and summary["split"] == ("development" if dev else "evaluation"), "incomplete scores")
    score24.save(root/"scores", *rows)
    return groups, summary


def _compare(scores, receipts, record):
    for folder in (scores, receipts):
        inventory(directory(folder), OUTPUT)
    inventory(directory(record), STANDARD)
    data = {}
    for src, dst in OUTPUT.items():
        raw = (scores/src).read_bytes()
        require(read(receipts/src, len(raw)) == raw, "score replay "+src)
        if dst in ("trials.csv", "summary.json"):
            require(read(record/dst, len(raw)) == raw, "registered score "+dst)
        data[dst] = raw
    return data


def _publish(target, data):
    # Validate all existing bytes first. The receipt is written last.
    for name, raw in data.items():
        path = target/name
        if os.path.lexists(path):
            require(read(path, len(raw)) == raw, "different existing "+name)
        part = target/(name+".part")
        if os.path.lexists(part):
            require(not os.path.lexists(path) and raw.startswith(read(part, len(raw))), "stale partial")
    for name, raw in data.items():
        put(target/name, raw)


def replay(cfg, target):
    """Same interface as archive19. Always refit, even with a populated output directory."""
    record, receipts = records.RECORDS/"E024", HERE/"receipts"
    require(encode(cfg) == encode(nameplate()), "index")
    master = owner.disclosed()
    evidence = _record(record, cfg)
    inventory(directory(receipts), OUTPUT)
    inputs = read(HERE/"input.json", LIMIT)
    prediction = read(HERE/"prediction.json", LIMIT)
    target = Path(target).absolute()
    for source in (HERE, records.RECORDS, records.PROTOCOLS):
        require(not target.is_relative_to(source) and not source.is_relative_to(target), "archive overlap")
    directory(target, new=not target.exists()).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        root = Path(tmp)/"replay"
        groups, summary = _refit(root, master, inputs, prediction, dev=False)
        data = _compare(root/"scores", receipts, record)
        require(owner.disclosed() == master and read(HERE/"input.json", LIMIT) == inputs
                and read(HERE/"prediction.json", LIMIT) == prediction
                and _record(record, cfg) == evidence, "archive changed during replay")
        _publish(target, data)
    return groups, summary


def _dev_check():
    """Two fits of only the four published development groups, in a disposable fixture."""
    from unittest import TestCase
    from unittest.mock import patch

    with TemporaryDirectory(dir=HERE) as tmp:
        base = Path(tmp)
        with patch.object(owner, "RUNTIME", base):
            owner.execute("dev")
        first = base/"dev"
        inputs = read(first/"input.json", LIMIT)
        prediction = _predict(first/"work", json.loads(inputs)["job"])
        scores = score24.evaluate(first, sha(prediction), True)
        receipts = base/"receipts"
        score24.save(receipts, *scores)
        record = base/"records/E024"
        # Synthetic standard wrapper, never a formal role or an archive to retain.
        cfg = dict(id="E024", kind="simulation", groups=4, fixture="public-development-only",
                   roles=dict(evaluation=ids(owner.DEV, 4)))
        proto = "protocols/E024.json"
        put(base/proto, encode(cfg))
        put(record/"summary.json", (receipts/"summary.json").read_bytes())
        put(record/"trials.csv", (receipts/"groups.csv").read_bytes())
        put(record/"manifest.json", encode(dict(id="E024", kind="simulation", schema=1,
            revision="fixture-only", dirty_inputs=False, rows=4, inputs={proto: sha(encode(cfg))},
            outputs={n: records.digest(record/n) for n in ("trials.csv", "summary.json")})))
        with patch.object(records, "ROOT", base), patch.object(records, "PROTOCOLS", base/"protocols"):
            _record(record, cfg)
        root = base/"again"
        groups, summary = _refit(root, owner.DEV, inputs, prediction, dev=True)
        require((groups, summary) == (scores[1], scores[3]), "dev audit")
        data = _compare(root/"scores", receipts, record)
        dest = base/"copies"
        _publish(dest, data)
        _publish(dest, data)
        inventory(dest, OUTPUT.values())
        for folder, names in ((receipts, OUTPUT), (record, ("trials.csv", "summary.json"))):
            for name in names:
                path = folder/name
                raw = path.read_bytes()
                path.write_bytes(bytes([raw[0] ^ 1])+raw[1:])
                with TestCase().assertRaises(ValueError):
                    _compare(root/"scores", receipts, record)
                path.write_bytes(raw)
        require(data == _compare(root/"scores", receipts, record), "fixture restoration")
        print("dev groups", len(groups), "prediction", sha(prediction),
              "scores", sha(data["receipt.json"]), "seven byte edits rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--dev-check", required=True, action="store_true")
    parser.parse_args()
    _dev_check()
