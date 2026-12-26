"""Assemble the E008 freeze from committed public objects only. Does not open instrument files."""
import subprocess
from population import ROOT, HERE, DATA, LOCK, EX, CHECK, SITE, c, require, encode, file_digest, read, sha, layout
from receipt import write_new, verify_rules, config
from prediction_stage import source_list, inputs, admission, passage

THEORY=ROOT/"01_基础知识"
GATE=dict(summary="06_实验与结果/replication/E008_phantoms/report/summary.json",
          summary_sha256="94f715699824f796877a21f7255ad0874a2c631c4dd9a21a428e320ac5f5c596",
          prediction_sha256="510bd6689cd3d06aea7bb3c9b5b62f0c112c43b9fe6b4eef7ba4c6732a56728f")
ASSETS="95ed7ca74c6fda00ec1effe1c914427da53cec861d97e04015e32d68f73b99a3"


def files():
    targets={
        HERE: "population.py receipt.py contrasts.py robust.py one_delivery.py precheck.py score_public.py make_lock.py",
        HERE.parent/"src/lunargs":"__init__.py records.py",
        DATA/"lunokhod_delivery": "__init__.py delivery.py registry.py",
        DATA/"lunokhod_rdr": "freeze.py score_memory.py protocol.json audit.json archive.csv products.csv key_index.csv windows.csv",
        SITE: "plan.md points.csv edges.csv centers.csv kernels.csv lock.json sources.csv",
        EX/"protocols": "E008.json E008_实施.md",
        EX/"reviews/R024": "README.md",
        THEORY/"edge_bounds": "bounds.py protocol.md",
        THEORY/"double_difference": "double_difference.py plan.md",
        THEORY/"bundle_bias": "channel.py partitions.py protocol.md",
        THEORY/"shared_pointing": "pressure.py PLAN.md",
        DATA/"beam_shift": "branch.py table.py",
        CHECK:"PLAN.md witness.py identity.py discs.py logic.py pins.json",
    }
    return [(folder/name).relative_to(ROOT).as_posix() for folder,names in targets.items() for name in names.split()]


def freeze():
    cfg=config("E008")
    require(len(layout()[-1])==cfg["same"]+cfg["cross"]==2579,"population")
    require(file_digest(ROOT/GATE["summary"])==GATE["summary_sha256"],"synthetic qualification digest")
    passage(GATE,read(ROOT/GATE["summary"]))
    require(sha(encode(inputs(ROOT)))==ASSETS,"asset roster")
    prediction=source_list(ROOT)
    scoring={f:file_digest(ROOT/f) for f in files()}
    digests={**prediction,**scoring,GATE["summary"]:GATE["summary_sha256"]}
    # Git HEAD and working files must match, including byte representation.
    for name,expected in digests.items():
        blob=subprocess.run(["git","-C",str(ROOT),"--no-replace-objects","show","HEAD:"+name],
                            capture_output=True,check=True).stdout
        require(sha(blob)==expected,"commit dependencies before freeze "+name)
    record=dict(id="E008",prediction=prediction,scoring=scoring,gate=GATE,assets_sha256=ASSETS)
    if LOCK.exists():
        require(encode(record)==LOCK.read_bytes(),"refuse replacement")
        digest=file_digest(LOCK)
    else:
        digest=write_new(LOCK,record)
    admission(ROOT,digest)
    require(verify_rules()==record,"gate implementation")
    return digest


if __name__=="__main__":
    print("E008 public freeze",freeze())
