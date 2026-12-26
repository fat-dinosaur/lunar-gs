"""Offline E019 replay of the publicly revealed input, isolated fit, and owner audit."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from lunargs.records import RECORDS, read_json, verify_record, digest
from custodian19 import HERE, DEV, generate, disclosed, encode, require, put
from score19 import evaluate, save


def ids(master, count):
    # As in E016 this is the relief RNG stream, shared across eight views.
    tag = b"E016/paired_relief/v1/relief/"
    return ["texture-"+str(int.from_bytes(sha256(
            tag+i.to_bytes(8,"big")+master[16:]).digest(),"big")) for i in range(count)]


def nameplate():
    master = bytes.fromhex(read_json(HERE/"reveal.json")["seed_hex"])
    return dict(id="E019", kind="simulation", version=1, unit="counterfactual group",
                record_type="retrospective index of precommitted code and protocol",
                registration="06_实验与结果/protocols/E019_实施.md",
                roles=dict(development=ids(DEV,4), evaluation=ids(master,64)),
                groups=64, scenes=512, joint_min=48, certified_difference_min=8)


def replay(cfg, target):
    record = RECORDS/"E019"
    verify_record(record)
    require(cfg == nameplate(), "index")
    receipts = HERE/"receipts"
    target = Path(target).resolve()
    target.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        root = Path(tmp)/"replay"
        metadata = generate(disclosed(), root, False, approved=True)
        require(encode(metadata) == (HERE/"input.json").read_bytes(), "regenerated input")
        work = root/"work"
        env = dict(os.environ)
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
            env[key] = "1"
        for op in ("predict","seal","verify"):
            subprocess.run([sys.executable,"-I","-B","-u","code/predict19.py",metadata["job"],op],
                           cwd=work,env=env,check=True)
        pin = digest(HERE/"prediction.json")
        require(digest(work/"prediction.json") == pin, "prediction replay")
        trials, groups, summary = evaluate(root, pin, False)
        save(root/"scores", trials, groups, summary)
        for key in ("manifest.json","trials.csv","groups.csv","summary.json"):
            data = (root/"scores"/key).read_bytes()
            require((receipts/key).read_bytes() == data, "score replay "+key)
            put(target/{"manifest.json":"receipt.json","trials.csv":"scenes.csv",
                        "groups.csv":"trials.csv"}.get(key,key), data)
        for key in ("trials.csv","summary.json"):
            require(digest(record/key)==digest(target/key), "registered score "+key)
    return groups, summary
