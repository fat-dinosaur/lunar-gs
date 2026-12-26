"""E016 full public, offline CPU replay. No private material or real observations."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from lunargs.records import ROOT, RECORDS, verify_record, write_csv, write_json, digest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(ROOT/"05_算法代码"),str(ROOT/"04_月球数据")]
from custodian16 import generate,lock,FREEZE
from predict16 import solve,ledger,put,require,sha,encode
from score16 import evaluate
from paired_batch import verify_inputs


def ids(master,count):
    # Group identities index relief, not an assertion that independent repeats
    # have been created from the eight correlated renderings of each group.
    tag=b"E016/paired_relief/v1/relief/"
    return ["texture-"+str(int.from_bytes(sha256(tag+i.to_bytes(8,"big")+
                    master[16:]).digest(),"big")) for i in range(count)]


def nameplate():
    master=bytes.fromhex(json.loads((HERE/"reveal.json").read_bytes())["seed_hex"])
    return dict(id="E016",kind="simulation",version=1,unit="counterfactual group",
                record_type="retrospective index of registered generators and decision rules",
                registration="06_实验与结果/protocols/E016_实施.md",
                script="06_实验与结果/replication/E016/score16.py",
                estimator="05_算法代码/guarded_relief",roles=dict(
                    development=ids(bytes(range(32)),4),evaluation=ids(master,64)))


def worker(job):
    folder,job_pin,rank,n=job
    solve(folder,job_pin,rank,n)


def replay(cfg,target,workers=2):
    record=verify_record(RECORDS/"E016")
    require(cfg==nameplate() and lock()==FREEZE.read_bytes(),"source, environment or protocol change")
    a=json.loads((HERE/"commitment.json").read_bytes())
    b=json.loads((HERE/"input.json").read_bytes())
    reveal=json.loads((HERE/"reveal.json").read_bytes())
    seed=bytes.fromhex(reveal["seed_hex"])
    require(sha(seed)==a["master_sha256"] and a["freeze_sha256"]==sha(lock()),"seed or source stamp")
    target.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target) as d:
        folder=Path(d)
        # The seed and labels have already been disclosed in a previous commit.
        require(b==generate(seed,folder,False,approved=True),"input reconstruction")
        work=folder/"work"
        if workers>1:
            from multiprocessing import get_context
            with get_context("spawn").Pool(workers) as pool:
                pool.map(worker,[(work,b["job"],rank,workers) for rank in range(workers)])
        else:
            worker((work,b["job"],0,1))
        raw=ledger(work,b["job"])
        require(raw==(HERE/"prediction.json").read_bytes() and sha(raw)==reveal["prediction_sha256"],
                "full prediction replay differs")
        put(work/"prediction.json",raw)
        rows,groups,stats=evaluate(folder,HERE,sha(raw),False)
        write_csv(folder/"trials.csv",rows)
        write_json(folder/"summary.json",stats)
        write_csv(folder/"groups.csv",groups)
        for name in ("trials.csv","summary.json","groups.csv"):
            h=record["outputs"].get(name,record["run"]["groups_sha256"])
            require(h==digest(folder/name),"score mismatch "+name)
            put(target/name,(folder/name).read_bytes())
    print("512 inputs and all predictions checked, 3072 exact optima and 5120 metrics replayed")
    return rows,stats
