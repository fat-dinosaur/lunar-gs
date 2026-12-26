"""Public replay for the E018 registered study. No access to a private job."""
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lunargs.records import ROOT, RECORDS, read_json, verify_record, digest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from custody18 import setup, put, require, sha
from predict18 import solve, ledger, check
from score18 import assess, summarize, reveal, csv as plain
from tabular import restore

ASSET=ROOT/"local/replication/E018/proofs18.zip"


def ids(master,groups):
    domain=b"E018/psf_pairs/v1/"
    return ["texture-"+str(int.from_bytes(sha256(domain+i.to_bytes(8,"big")+master).digest(),"big"))
            for i in range(groups)]


def seed():
    return bytes.fromhex(read_json(HERE/"reveal.json")["artificial_seed_hex"])


def nameplate():
    return dict(id="E018",kind="simulation",version=1,unit="paired texture group",
            record_type="retrospective index of the registered generator and decisions",
            registration="06_实验与结果/protocols/E018_实施.md",
            roles=dict(development=ids(bytes(range(32)),4),evaluation=ids(seed(),64)),
            groups=64,requests=9216,primary_requests=1536,
            empirical_threshold=48,windows=[4,8],sigma=.75,box=1.)


def raw_records(path):
    lock=read_json(HERE/"proofs.json")
    require(path.stat().st_size==lock["bytes"] and digest(path)==lock["zip_sha256"],"proof asset")
    with ZipFile(path) as z:
        require(z.namelist()==["predictions.jsonl"] and
                z.infolist()[0].file_size==lock["jsonl_bytes"]<64*1024*1024,"proof inventory")
        blob=z.read("predictions.jsonl")
    require(sha(blob)==lock["jsonl_sha256"],"proof payload")
    pieces=blob.splitlines(keepends=True)
    require(len(pieces)==9216,"certificate count")
    return pieces


def worker(args):
    solve(*args)


def replay(cfg,target):
    record=RECORDS/"E018"
    verify_record(record)
    require(cfg==nameplate(),"invalid nameplate")
    receipt=read_json(record/"receipt.json")
    r=read_json(HERE/"reveal.json")
    f=read_json(HERE/"commitment.json")
    a=read_json(HERE/"input.json")
    require(sha(seed())==f["seed_sha256"]==a["seed_sha256"] and
            f["freeze"]==digest(HERE/"freeze.json") and f["groups"]==64 and
            r["input_sha256"]==receipt["input"]==digest(HERE/"input.json") and
            r["prediction_sha256"]==receipt["prediction"]==digest(HERE/"prediction.json") and
            r["score_sha256"]==digest(record/"receipt.json") and
            r["table_sha256"]==digest(HERE/"raw_tables/tables.json"),"broken commitment")
    raw_table=restore(HERE/"raw_tables",{"requests.csv":receipt["files"]["requests.csv"]})["requests.csv"]
    expected=read_json(HERE/"prediction.json")["predictions"]
    target=Path(target)
    target.mkdir(parents=True,exist_ok=True)
    workers=int(os.getenv("E018_WORKERS","3"))
    require(1<=workers<=8,"set E018_WORKERS to 1..8")
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    with TemporaryDirectory(dir=target) as tmp:
        run=Path(tmp)/"replay"
        inp=setup(run,seed(),64,False)
        require(inp==(HERE/"input.json").read_bytes(),"regenerated input")
        work=run/"work"
        archived=ASSET.exists() and os.getenv("E018_REFIT")!="1"
        if archived:
            print("Reading hash-checked integer witnesses and point proposals",flush=True)
            data=raw_records(ASSET)
        else:
            print("Recomputing 9216 predictions in",workers,"processes",flush=True)
            jobs=[(work,a["job"],w,workers) for w in range(workers)]
            if workers==1:
                worker(jobs[0])
            else:
                from multiprocessing import get_context
                with get_context("spawn").Pool(workers) as pool:
                    pool.map(worker,jobs)
            require(ledger(work,a["job"])==(HERE/"prediction.json").read_bytes(),"refit differs")
            data=[(work/"output"/(k+".json")).read_bytes() for k in sorted(expected)]
        truth=reveal(run/"custody",a["private"],dev=False,group_count=64)
        require(set(truth)==set(expected) and len(expected)==9216,"mapping")
        rows=[]
        for k,b in zip(sorted(expected),data,strict=True):
            require(sha(b)==expected[k],"prediction "+k)
            rows.append(assess(k,check(b),truth[k]))
            if len(rows)%1024==0:
                print("checked",len(rows),flush=True)
        rows.sort(key=lambda x:(x["group"],x["case"],x["m"]))
        groups,stats=summarize(rows,64,False)
        require(plain(rows)==raw_table,"request rows differ")
        require(groups==(record/"groups.csv").read_bytes()==(record/"trials.csv").read_bytes()
                and stats==(record/"summary.json").read_bytes(),"scores differ")
        for fn,b in (("trials.csv",groups),("summary.json",stats),("requests.csv",raw_table)):
            key="groups.csv" if fn=="trials.csv" else fn
            require(sha(b)==receipt["files"][key],"receipt "+key)
            put(target/fn,b)
    return list(csv.DictReader(StringIO(groups.decode("ascii")))),read_json(target/"summary.json")
