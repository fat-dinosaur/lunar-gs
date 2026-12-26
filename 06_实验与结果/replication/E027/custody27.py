"""Single-master custody, separated prediction, post-disclosure grading and replay."""
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ALG=ROOT/"05_算法代码"
DATA=ROOT/"04_月球数据"
PLAN=HERE.parents[1]/"protocols/E027_实施.md"
HOME=ROOT/"local/external/E027"
DEV=bytes(range(32))
STAGES=("commitment.json","input.json","prediction.json","reveal.json")
sys.path[:0]=list(map(str,(HERE,ALG,DATA)))
from predict27 import METHODS,audit_files,encode,put,require,sha
PREV=HERE.parent/"E026"
sys.path.append(str(PREV))
from custody26 import inputs,stream_id
from score27 import reports,FAMILIES
import numpy as np
import scipy


def solve_files():
    return {"predict27.py":HERE/"predict27.py",
            **{"morph_linear/"+n:ALG/"morph_linear"/n
               for n in ("__init__.py","contrasts.py","energy.py","local_metric.py","screen.py","spatial.py")},
            **{"blind_linear_risk/"+n:ALG/"blind_linear_risk"/n
               for n in ("__init__.py","engine.py","bank.py","waves.py")},
            "paired_innovation/__init__.py":ALG/"paired_innovation/__init__.py",
            **{"guarded_detail/"+n:ALG/"guarded_detail"/n for n in ("__init__.py","operators.py","segments.py")},
            **{"relief_fission/"+n:DATA/"relief_fission"/n for n in ("__init__.py","public.py")}}


def freeze():
    paths=[*solve_files().values(),PLAN,HERE/"custody27.py",HERE/"score27.py",
           HERE/"PLAN.md",HERE/"ballots27.py",HERE/"test27.py",
           PREV/"custody26.py",PREV/"predict26.py",PREV/"score26.py",
           HERE.parents[1]/"protocols/E026_实施.md",
           ALG/"morph_linear/PLAN.md",ALG/"morph_linear/THEORY.md",ALG/"morph_linear/release.csv",
           HERE.parents[1]/"reviews/R105/shape.py",
           ALG/"blind_linear_risk/METHOD.md", DATA/"relief_fission/PLAN.md",DATA/"relief_fission/private.py"]
    return encode(dict(id="E027",groups=64,cases=768,source={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in paths},
                       environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                        system=platform.system(),machine=platform.machine(),threads=1,
                                        MKL_CBWR="AVX2",MKL_DYNAMIC="FALSE"),methods=METHODS))


def pinned():
    lock=freeze()
    require((HERE/"freeze.json").read_bytes()==lock,"frozen software or code differs")
    return lock


def commitment(master,dev):
    require(type(master) is bytes and len(master)==32 and (master==DEV)==dev,"master split")
    return encode(dict(id="E027",freeze=sha(freeze()),development=dev,
                       master=sha(b"E027/seed/v1\0"+master)))


def begin(folder,master,dev):
    commit=commitment(master,dev)
    put(folder/STAGES[0],commit)
    records=inputs(master,dev)
    for k,(_,_,_,raw) in records.items():
        put(folder/"work/in"/(k+".bin"),raw)
    dataset=encode(dict(id="E027",commitment=sha(commit),files={k:v[0] for k,v in records.items()}))
    put(folder/"work/input.json",dataset)
    audit_files(folder/"work/in",json.loads(dataset)["files"],"bin")
    put(folder/STAGES[1],dataset)
    return dataset


def infer(folder,expected):
    """No labels or generator in work. Source, input and output inventories checked."""
    w=(folder/"work").absolute()
    require((w/"input.json").read_bytes()==expected,"input")
    src=json.loads(expected)
    require(src["id"]=="E027" and src["commitment"]==sha((folder/STAGES[0]).read_bytes())
            and encode(src)==expected,"input ledger")
    commit=json.loads((folder/STAGES[0]).read_bytes())
    files=src["files"]
    require(commit["id"]=="E027" and commit["freeze"]==sha(freeze()) and
            type(commit["development"]) is bool and
            list(files)==[f"{i:04d}" for i in range(48 if commit["development"] else 768)] and
            list(files.values())==sorted(set(files.values())),"input split")
    manifest=solve_files()
    require(len(manifest)==17,"prediction whitelist")
    for p,src in manifest.items():
        put(w/"code"/p,src.read_bytes())
    def check_code():
        require((w/"input.json").read_bytes()==expected,"changed input ledger")
        require(not w.is_symlink() and not w.is_junction(),"linked workspace")
        paths=list((w/"code").rglob("*"))
        require(all(not p.is_symlink() and not p.is_junction() for p in [w/"code",*paths])
                and {p.relative_to(w/"code").as_posix() for p in paths if p.is_dir()}
                =={Path(n).parent.as_posix() for n in manifest if "/" in n}
                and {p.relative_to(w/"code").as_posix() for p in paths if p.is_file()}==set(manifest)
                and all((w/"code"/p).read_bytes()==s.read_bytes() for p,s in manifest.items()),"predictor inventory")
        require({p.name for p in w.iterdir()}<={"in","out","code","input.json","prediction.json"},"extra item in work")
    check_code()
    subprocess.run([sys.executable,"-I","-B","-X","utf8","-u",str(w/"code/predict27.py"),sha(expected)],
                   cwd=w,check=True)
    check_code()
    raw=(w/STAGES[2]).read_bytes()
    doc=json.loads(raw)
    require(set(doc["files"])==set(json.loads(expected)["files"]) and doc["input"]==sha(expected)
            and doc["id"]=="E027" and encode(doc)==raw,"seal")
    audit_files(w/"out",doc["files"],"bin")
    audit_files(w/"in",json.loads(expected)["files"],"bin")
    put(folder/STAGES[2],raw)
    return raw


def disclosure(master,pred):
    return encode(dict(id="E027",master=master.hex(),prediction=sha(pred)))


def validate_prediction(folder,master,dev,pred):
    """Match the public chain and attached payloads before either disclosure or grading."""
    commit=commitment(master,dev)
    require((folder/STAGES[0]).read_bytes()==commit,"seed")
    data=(folder/STAGES[1]).read_bytes()
    w=folder/"work"
    require((w/STAGES[1]).read_bytes()==data and (w/STAGES[2]).read_bytes()==pred
            and (folder/STAGES[2]).read_bytes()==pred,"work receipts")
    observations=json.loads(data)["files"]
    estimates=json.loads(pred)["files"]
    ids=[f"{i:04d}" for i in range(48 if dev else 768)]
    require(list(observations)==list(estimates)==ids and
            list(observations.values())==sorted(set(observations.values())),"anonymous order")
    require(data==encode(dict(id="E027",commitment=sha(commit),files=observations)) and
            pred==encode(dict(id="E027",input=sha(data),files=estimates)),"receipt chain")
    audit_files(w/"in",observations,"bin")
    audit_files(w/"out",estimates,"bin")


def grade(folder,master,dev,pred):
    require((folder/STAGES[3]).read_bytes()==disclosure(master,pred),"disclosure")
    validate_prediction(folder,master,dev,pred)
    data=(folder/STAGES[1]).read_bytes()
    rows=inputs(master,dev)
    require(data==encode(dict(id="E027",commitment=sha(commitment(master,dev)),
                              files={k:v[0] for k,v in rows.items()})),"regenerated inputs")
    data=reports({k:(g,t) for k,(_,g,t,_) in rows.items()},folder/"work/out",json.loads(pred)["files"],dev)
    manifest=encode(dict(id="E027",prediction=sha(pred),files={k:sha(b) for k,b in data.items()}))
    for name,raw in {**data,"receipt.json":manifest}.items():
        put(folder/"scores"/name,raw)
    return data


def replay(folder,dev):
    if dev:
        seed=DEV
    else:
        lock=pinned()
        seed=bytes.fromhex(json.loads((HERE/STAGES[3]).read_bytes())["master"])
    expected=begin(folder,seed,dev)
    if not dev:
        for name in STAGES[:2]:
            require((folder/name).read_bytes()==(HERE/name).read_bytes(),"input replay")
    raw=infer(folder,expected)
    put(folder/STAGES[3],disclosure(seed,raw))
    if not dev:
        for name in STAGES[2:]:
            require((folder/name).read_bytes()==(HERE/name).read_bytes(),"seal replay")
    scores=grade(folder,seed,dev,raw)
    if not dev:
        require(pinned()==lock,"freeze changed during replay")
    return scores


def main(task):
    folder=HOME/"formal"
    # Every formal operation requires a distinct command and the prior public ledger.
    if task=="dev":
        scores=replay(HOME/"dev"/sha(freeze())[:16],True)
        print("development",sha(scores["summary.json"]))
        return
    if task=="freeze":
        put(HERE/"freeze.json",freeze())
        print("freeze",sha(pinned()))
        return
    lock=pinned()
    master=HOME/"held"/"master.bin"
    if task=="replay":
        data=replay(HOME/"replay",False)
        print("repeat",sha(data["summary.json"]))
        return
    if task=="draw":
        require(not any((HERE/k).exists() for k in STAGES),"existing commitment")
        master.parent.mkdir(parents=True,exist_ok=True)
        # No redraw if interrupted.
        with master.open("xb") as f:
            f.write(os.urandom(32))
    seed=master.read_bytes()
    require(len(seed)==32 and seed!=DEV,"master")
    order=("draw","prepare","solve","release","score")
    position=order.index(task)
    for i,name in enumerate(STAGES):
        if i<position:
            require((HERE/name).read_bytes()==(folder/name).read_bytes(),"public stage "+name)
        else:
            require(not (HERE/name).exists(),"out of order")
    if task!="draw":
        require((folder/STAGES[0]).read_bytes()==commitment(seed,False),"master commitment")
    if task=="draw":
        put(folder/STAGES[0],commitment(seed,False))
    elif task=="prepare":
        begin(folder,seed,False)
    elif task=="solve":
        infer(folder,(HERE/STAGES[1]).read_bytes())
    elif task=="release":
        pred=(HERE/STAGES[2]).read_bytes()
        validate_prediction(folder,seed,False,pred)
        put(folder/STAGES[3],disclosure(seed,pred))
    else:
        data=grade(folder,seed,False,(HERE/STAGES[2]).read_bytes())
        require(pinned()==lock,"freeze changed during grade")
        print("grade",sha(data["summary.json"]))
        return
    require(pinned()==lock,"freeze changed")
    name=STAGES[position]
    print(task,name,sha((folder/name).read_bytes()))


if __name__=="__main__":
    require(len(sys.argv)==2 and sys.flags.isolated and sys.dont_write_bytecode,"use -I -B")
    main(sys.argv[1])
