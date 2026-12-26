"""R078. Static Git blobs and an independent dummy write sequence only."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

REV="f0296839960288b971bf10d904e8b239d2c27994"
PLAN_REV="6f58b2ed73a727d8cf460731bdb9df2b635e9e18"
EX="06_实验与结果/"
DATA="04_月球数据/"
R63=EX+"reviews/R063/"
ALG="05_算法代码/"
CONTROL=EX+"replication/E022/control22.py"
LOCK=EX+"protocols/E022_sources.json"
PLAN=EX+"reviews/R072/PLAN.md"
VERIFIER=ALG+"aperture_image/verify_public.py"
ALLOW={CONTROL,LOCK,PLAN,VERIFIER}
ALLOW.update(R63+n for n in ("PLAN.md","review63.py","r63base.py","r63release.py","r63gate.py"))
ALLOW.update(DATA+"aperture_delivery/"+n for n in ("source.py","preflight.py","gate.py"))
ALLOW.update(DATA+"aperture_transport/"+n for n in ("transport.py","trust.py"))
ALLOW.update(ALG+"aperture_score/"+n for n in ("__init__.py","inputs.py"))


def check(ok):
    if not ok:
        raise AssertionError("review assumption changed")


def blob(key):
    check(key in ALLOW)
    rev=PLAN_REV if key==PLAN else REV
    return subprocess.check_output(["git","show",rev+":"+key])


def sha(raw):
    return sha256(raw).hexdigest()


def encoded(value,pretty=False):
    if pretty:
        return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def parse(key):
    return ast.parse(blob(key).decode("utf-8"))


def literals(tree):
    values={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            try:
                values[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):
                continue
    return values


def functions(tree):
    return {f.name:f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef)}


def calls(fn,name):
    return sorted((n for n in ast.walk(fn) if isinstance(n,ast.Call) and
                   ast.unparse(n.func)==name),key=lambda n:n.lineno)


def audit_pins(c):
    lock=json.loads(blob(LOCK))
    prediction,scoring=lock["prediction"],lock["scoring"]["required"]
    check((len(prediction),len(scoring))==(88,68))
    check(sha(blob(LOCK))==c["FREEZE"] and lock["gate"]["summary_sha256"]==c["GATE"])
    check(sha(blob(VERIFIER))==c["PUBLIC_CHECK"])
    excluded={CONTROL,DATA+"aperture_transport/trust.py"}
    check(not (excluded & (prediction.keys()|scoring.keys())))
    check(not any("/R072/" in n for n in prediction.keys()|scoring.keys()))
    src=literals(parse(DATA+"aperture_delivery/source.py"))
    pre=literals(parse(DATA+"aperture_delivery/preflight.py"))
    proof=dict(trial="E022",source_trial="E020",site="EIMMARTA",side="RR",
               geometry_commit=src["GEOMETRY"],custody_commit=src["CUSTODY_COMMIT"],
               sha256_lf=src["HORIZONTAL"]|src["CUSTODY"],
               manifest_sha256_lf=pre["PLAN"],ledger_sha256_lf=pre["LEDGERS"])
    check(sha(encoded(proof))==c["PROOF"])
    b=literals(parse(R63+"r63base.py"))
    check(b["PROTOCOL_REV"]==literals(parse(DATA+"aperture_delivery/gate.py"))["PROTOCOL"])
    contract=dict(reviewer="R063",schema=b["SCHEMA"],trial="E022",source_trial="E020",
                  reference=b["BASE"],protocol_commit=b["PROTOCOL_REV"],
                  files={n:sha(blob(R63+n)) for n in
                         ("PLAN.md","r63base.py","r63release.py","r63gate.py","review63.py")},
                  eligibility="fixed_point",order="spots.csv",n=3374,windows=364,
                  quantitative_domains=["common6","common"],support_unit="D5",
                  declined="retain original denominator",can_approve=False)
    check(sha(encoded(contract,True))==c["CONTRACT"]==lock["scoring"]["review_contract_sha256"])
    check(literals(parse(DATA+"aperture_transport/trust.py"))["CONTROLLER_SHA256"] is None)
    return dict(source_counts=[88,68],pins_matching=["FREEZE","GATE declaration","PUBLIC_CHECK",
                "PROOF","CONTRACT","PROTOCOL_REV"],outside_lock=["R072","controller","trust"],
                controller_enabled_at_commit=False)


def flow(tree):
    settle=functions(tree)["settle"]
    tx=functions(parse(DATA+"aperture_transport/transport.py"))
    score=functions(parse(ALG+"aperture_score/__init__.py"))
    reviewer=functions(parse(R63+"review63.py"))
    for fn,label,method in ((tx["preflight"],"preflight",False),(tx["deliver"],"ticket.deliver",True),
                            (reviewer["target_links"],"review63.target_links",False),
                            (score["evaluate"],"score.evaluate",False)):
        call,=calls(settle,label)
        check(len(fn.args.args)==len(call.args)+int(method))
        check({k.arg for k in call.keywords}=={k.arg for k in fn.args.kwonlyargs})
    check("recount(rows, records, files)" in blob(PLAN).decode())
    check(ast.unparse(calls(settle,"recount")[0])=="recount(rows, records, bundle)")
    seq={k:[n.lineno for n in calls(settle,k)] for k in
         ("preflight","review63.target_links","await_decision","ticket.deliver","score.evaluate",
          "score.audit","store","recount")}
    check(seq["ticket.deliver"][0]<seq["score.evaluate"][0]<seq["score.audit"][0]<
          seq["store"][0]<seq["recount"][0]<seq["store"][1])
    loop=next(n for n in ast.walk(settle) if isinstance(n,ast.For) and
              ast.unparse(n.iter)=="bundle.items()")
    check(loop.body[0].lineno==seq["store"][0])
    check(len(calls(tree,"recount"))==1)
    out=[ast.literal_eval(n) for n in next(node.value.keys for node in ast.walk(score["_package"])
          if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=="files")]
    out.append("audit.json")
    check(len(set(out))==7)
    inputs=functions(parse(ALG+"aperture_score/inputs.py"))
    check(calls(score["_package"],"eligibility") and calls(inputs["eligibility"],"validate_protocol"))
    return seq,out


def artificial_faults(names):
    # Only the order of publication. No real inputs, applications, approvals or private paths.
    observed={}
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as path:
        for case in ("ok","collision","after_7","null_check","encode_error"):
            folder=Path(path)/case
            folder.mkdir()
            payload={k:b"placeholder" for k in names}
            if case=="collision":
                (folder/names[2]).write_bytes(b"preexisting")
            saved=0
            visited=False
            done=False
            try:
                for k,v in payload.items():
                    with (folder/k).open("xb") as f:
                        f.write(v)
                    saved+=1
                visited=True
                if case=="after_7":
                    raise ValueError("independent disagreement")
                result={"ok":True}
                if case=="null_check":
                    result=None
                if case=="encode_error":
                    result={"nonfinite":float("inf")}
                (folder/"recount.json").write_bytes(encoded(result,True))
                done=True
            except (FileExistsError,ValueError):
                pass
            observed[case]=[saved,visited,done]
    check(observed=={"ok":[7,True,True],"collision":[2,False,False],"after_7":[7,True,False],
                     "null_check":[7,True,True],"encode_error":[7,True,False]})
    return observed


def main():
    tree=parse(CONTROL)
    seq,outputs=flow(tree)
    result=dict(revision=REV,controller_sha256=sha(blob(CONTROL)),static=audit_pins(literals(tree)),
                lines=seq,package_order=outputs,synthetic_write_order=artificial_faults(outputs))
    print(encoded(result,True).decode(),end="")


if __name__=="__main__":
    main()
