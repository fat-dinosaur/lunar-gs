"""End-to-end test of the unapproved review, exclusively on ephemeral in-memory drawings."""
from contextlib import contextmanager
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

from declarations import WINDOW, rows
from frozen import HERE, IDS, VIEWS, compare, encode, portable, require, sha
from gate import checker
from layout import roster
from rehearsal import artificial
from review import configure, examine, save


def fake_pool(files):
    from connections import definitions
    from preflight import STAGE, literal
    raw = files[STAGE+"sensor.py"]
    pids = literal(raw,"PIDS")
    require(pids==tuple(VIEWS),"unexpected stage cameras")
    wrapper = definitions(raw,"main_pair",contextmanager=contextmanager,PIDS=pids).main_pair

    class Pair(dict):
        solution,timing,bus,head,engine = "grail","pds3","v02","v07","cspice"

    cases = {"ok":None,"abort":RuntimeError,"dirty":ValueError,"short":ValueError,
             "reverse":ValueError,"wrong_head":ValueError,"leak":ValueError}
    for state,error in cases.items():
        events = []
        pool = SimpleNamespace(count=int(state=="dirty"))
        def total(name):
            require(name=="ALL","pool type")
            events.append(pool.count)
            return pool.count
        pool.ktotal = total

        @contextmanager
        def pair():
            pool.count = 11 if state=="short" else 12
            fake = Pair.fromkeys(pids[::-1] if state=="reverse" else pids)
            if state=="wrong_head":
                fake.head = "v06"
            try:
                yield fake
            finally:
                pool.count = int(state=="leak")

        try:
            with wrapper(SimpleNamespace(PIDS=pids,pair=pair),pool):
                if state=="abort":
                    raise RuntimeError("synthetic interruption")
        except (ValueError,RuntimeError) as exc:
            require(type(exc) is error,"unexpected exception "+state)
        else:
            require(error is None,"missing failure "+state)
        expected = [1] if state=="dirty" else [0,11 if state=="short" else 12,int(state=="leak")]
        require(events==expected,"pool transitions "+state)
    return len(cases)


def toy_sensor(src,windows):
    """Public coordinates plus fictional signatures. Never inspect any product or pass a path."""
    obj = json.loads(src.public("prediction.json"))
    for k,r,row in zip(IDS,obj["records"],windows,strict=True):
        raw = json.loads(src.public(k+".json"))
        zero = {pid:dict(sample=float(row[f"s{i}"]),line=float(row[f"l{i}"]),inside=True,reason="ok")
                for i,pid in enumerate(VIEWS,1)}
        starts = [round(h["line"])-200 for h in zero.values()]
        raw["sensor"] = dict(zero_height=zero,line0=starts,actual_line0=starts,finite=[2000000]*2,
                            strip_sha256=[sha(f"R056-toy-{i}-{s}".encode()) for i,s in enumerate(starts)])
        b = src.public_data[k+".json"] = src.local_data[k]["receipt.json"] = encode(raw)
        r["receipt_sha256"] = sha(b)
    data = src.public_data["prediction.json"] = encode(obj)
    src.expected = sha(data)


def mutations(m):
    count = 0
    for key in ("prediction","assets"):
        for label in m.synthetic.job()[key]:
            for op in ("alter","remove","rename"):
                job = m.synthetic.job()
                v = job[key].pop(label)
                if op=="alter":
                    job[key][label] = ("1" if v[0]=="0" else "0")+v[1:]
                elif op=="rename":
                    job[key][label+".other"] = v
                try:
                    m.identity.check_job(job,sha(encode(job)))
                except ValueError as e:
                    require("allowlist" in str(e),"incorrect pin failure")
                    count += 1
                else:
                    raise ValueError("unexpected approval of a changed identity")
    return count


def gate_regression(m,schema):
    check = checker(schema)
    def issue(**updates):
        obj = dict(schema=schema,split="test",primary="common6",n=5,qualified=4,qualified10=3,
                   dangerous=0,proceed=True,extension_pass=False,extension_losses=1,
                   prediction_sha256="2"*64,artifacts={k:sha(k.encode()) for k in
                   ("cases","methods","edges","sectors","bearings")})
        obj.update(updates)
        job = m.synthetic.job()
        gate = job["gate"] = dict(summary_sha256=sha(encode(obj)),prediction_sha256="2"*64)
        lock = encode(dict(id="E020",prediction=job["prediction"],assets_sha256=sha(encode(job["assets"])),
                           gate=dict(gate,summary="06_实验与结果/replication/E020_toy/summary.json")))
        job["freeze_sha256"] = sha(lock)
        return check.bind(lock,encode(obj),job,sha(encode(job)))
    for six in (4,5):
        for ten in range(six+1):
            result = issue(qualified=six,qualified10=ten,extension_losses=six-ten,extension_pass=ten>=4)
            require(result["extension_pass"] is (ten>=4),"artificial gate drift")
    faults = [dict(schema="E014.JACKSONPK01.double-right.synthetic.1"),dict(n=5.0),dict(qualified=True),
              dict(qualified=3,extension_losses=0),dict(qualified10=5),dict(dangerous=1),
              dict(extension_pass=True),dict(extension_losses=True),dict(primary="common"),
              dict(split="dev"),dict(prediction_sha256="3"*64),dict(artifacts={})]
    for patch in faults:
        try:
            issue(**patch)
        except ValueError:
            continue
        raise ValueError("bad gate accepted")
    return dict(admissible_combinations=11,rejected_faults=len(faults))


def test(files,pins,schema):
    with portable(files) as m:
        configure(files,m,deepcopy(pins))
        failures = mutations(m)
        gate = gate_regression(m,schema)
        stations,geometry = roster(files,m)
        require(encode(geometry)==(HERE/"horizontal.json").read_bytes(),"roster changed")
        src,_ = artificial(m.synthetic,files,stations)
        toy_sensor(src,rows(files[WINDOW]))
        try:
            examine(files,m,src,stations,src.job,src.expected,synthetic=False)
        except ValueError as e:
            require("source type" in str(e),"wrong source failure")
        else:
            raise ValueError("fixture passed as actual output")
        audit = examine(files,m,src,stations,src.job,src.expected,synthetic=True)
        require(audit["max_zero_projection_error_px"]==0 and audit["n"]==364 and
                audit["totals"]==json.loads((HERE/"rehearsal.json").read_bytes())["totals"],
                "unexpected rehearsal migration")
        try:
            save(m,audit)
        except ValueError as e:
            require("unapproved review" in str(e),"wrong output failure")
        else:
            raise ValueError("fixture cannot be saved as an actual review")
        return dict(official_review=False,synthetic_only=True,assets_opened=False,
                    all_source_and_asset_faults_rejected=failures,
                    camera_rows_compared=728,totals=audit["totals"],gate=gate,
                    source_count=audit["job_audit"]["source_count"],
                    asset_count=audit["job_audit"]["asset_count"])


if __name__=="__main__":
    if sys.argv[1:]==["--preliminary"]:
        from declarations import fixed, instruments
        from published import sources
        files = sources()
        fixed(files)
        pins = dict(image="R056.local-fixture",files={k:sha(v) for k,v in files.items()},inputs=instruments(files))
        compare("dry_run.json",test(files,pins,"E020.review.toy"))
    else:
        require(not sys.argv[1:],"unexpected arguments")
        from preflight import inventory
        files,pins,record = inventory()
        require(encode(record)==(HERE/"preflight.json").read_bytes(),"release changed")
        count = fake_pool(files)
        report = test(files,pins,record["gate_schema"])
        require(report["all_source_and_asset_faults_rejected"]==321,"not all mutations checked")
        compare("review_test.json",dict(**report,synthetic_pool_tests=count,
                                      preflight_sha256=sha(encode(record))))
