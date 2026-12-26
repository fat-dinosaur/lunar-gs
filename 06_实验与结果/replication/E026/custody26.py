"""Single-master custody, separated prediction, post-disclosure grading and replay."""
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ALG=ROOT/"05_算法代码"
DATA=ROOT/"04_月球数据"
PLAN=HERE.parents[1]/"protocols/E026_实施.md"
HOME=ROOT/"local/external/E026"
DEV=bytes(range(32))
STAGES=("commitment.json","input.json","prediction.json","reveal.json")
sys.path[:0]=list(map(str,(HERE,ALG,DATA)))
from predict26 import METHODS,audit_files,encode,put,require,sha
from score26 import reports,FAMILIES
import numpy as np
import scipy
from relief_fission.private import _stream,generate
from relief_fission.public import factor


def solve_files():
    return {"predict26.py":HERE/"predict26.py",
            **{"blind_linear_risk/"+n:ALG/"blind_linear_risk"/n
               for n in ("__init__.py","engine.py","bank.py","waves.py")},
            "paired_innovation/__init__.py":ALG/"paired_innovation/__init__.py",
            **{"guarded_detail/"+n:ALG/"guarded_detail"/n for n in ("__init__.py","operators.py","segments.py")},
            **{"relief_fission/"+n:DATA/"relief_fission"/n for n in ("__init__.py","public.py")}}


def freeze():
    paths=[*solve_files().values(),PLAN,HERE/"custody26.py",HERE/"score26.py",
           HERE/"test26.py",HERE.parents[1]/"reviews/R105/shape.py",
           ALG/"blind_linear_risk/METHOD.md", DATA/"relief_fission/PLAN.md",DATA/"relief_fission/private.py"]
    return encode(dict(id="E026",groups=64,cases=768,source={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in paths},
                       environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                        system=platform.system(),machine=platform.machine()),methods=METHODS))


def pinned():
    lock=freeze()
    require((HERE/"freeze.json").read_bytes()==lock,"frozen software or code differs")
    return lock


def inputs(master,dev):
    """New midpoint uses the same white realization as the two endpoints."""
    require(len(master)==32 and (master==DEV)==dev,"split")
    seq=[]
    f=2*np.pi*np.arange(65)/65
    ratio=1.5*np.sqrt(330/201670.)*(16+12*np.cos(f)+2*np.cos(2*f))
    multiplier=np.sqrt((1+ratio**2)/2.)
    for g in range(4 if dev else 64):
        batch=generate(master,g)
        for j,family in enumerate(FAMILIES):
            a,b=batch[2*j:2*j+2]
            require(family==a["family"]==b["family"] and np.array_equal(a["x"],b["x"]) and
                    np.array_equal(a["zeta"],b["zeta"]),"paired worlds")
            xi=_stream(master,g,family,"xi").standard_normal((65,65))
            nominal=factor(xi)
            middle=np.fft.ifft(np.fft.fft(nominal,axis=1)*multiplier,axis=1)
            require(abs(middle.imag).max()<1.e-11,"frequency symmetry")
            m=dict(a,regime="middle",y=a["y"]-nominal+middle.real)
            for t in (a,m,b):
                raw=b"".join(np.asarray(t[k],dtype="<f8").tobytes() for k in ("y","zeta"))
                seq.append((sha(raw),g,t,raw))
    require(len(set(v[0] for v in seq))==len(seq),"identical observations")
    return {f"{i:04d}":v for i,v in enumerate(sorted(seq,key=lambda v:v[0]))}


def stream_id(master,g):
    import hmac
    msg=b"E025/relief_fission/v1/"+g.to_bytes(8,"big")+b"/smooth/terrain"
    return "texture-"+str(int.from_bytes(hmac.digest(master,msg,"sha256"),"big"))


def commitment(master,dev):
    return encode(dict(id="E026",freeze=sha(freeze()),development=dev,
                       master=sha(b"E026/seed/v1\0"+master)))


def begin(folder,master,dev):
    commit=commitment(master,dev)
    put(folder/STAGES[0],commit)
    records=inputs(master,dev)
    for k,(_,_,_,raw) in records.items():
        put(folder/"work/in"/(k+".bin"),raw)
    dataset=encode(dict(id="E026",commitment=sha(commit),files={k:v[0] for k,v in records.items()}))
    put(folder/"work/input.json",dataset)
    audit_files(folder/"work/in",json.loads(dataset)["files"],"bin")
    put(folder/STAGES[1],dataset)
    return dataset


def infer(folder,expected):
    """No labels or generator in work. Source, input and output inventories checked."""
    w=folder/"work"
    require((w/"input.json").read_bytes()==expected,"input")
    manifest=solve_files()
    for p,src in manifest.items():
        put(w/"code"/p,src.read_bytes())
    def check_code():
        require({p.relative_to(w/"code").as_posix() for p in (w/"code").rglob("*") if p.is_file()}==set(manifest)
                and all((w/"code"/p).read_bytes()==s.read_bytes() for p,s in manifest.items()),"predictor inventory")
        require({p.name for p in w.iterdir()}<={"in","out","code","input.json","prediction.json"},"extra item in work")
    check_code()
    subprocess.run([sys.executable,"-I","-B","-X","utf8","-u",str(w/"code/predict26.py"),sha(expected)],
                   cwd=w,check=True)
    check_code()
    raw=(w/STAGES[2]).read_bytes()
    doc=json.loads(raw)
    require(set(doc["files"])==set(json.loads(expected)["files"]) and doc["input"]==sha(expected)
            and doc["id"]=="E026" and encode(doc)==raw,"seal")
    audit_files(w/"out",doc["files"],"bin")
    audit_files(w/"in",json.loads(expected)["files"],"bin")
    put(folder/STAGES[2],raw)
    return raw


def disclosure(master,pred):
    return encode(dict(id="E026",master=master.hex(),prediction=sha(pred)))


def grade(folder,master,dev,pred):
    require((folder/STAGES[3]).read_bytes()==disclosure(master,pred),"disclosure")
    require((folder/STAGES[0]).read_bytes()==commitment(master,dev),"seed")
    data=(folder/STAGES[1]).read_bytes()
    rows=inputs(master,dev)
    require(data==encode(dict(id="E026",commitment=sha(commitment(master,dev)),
                              files={k:v[0] for k,v in rows.items()})),"regenerated inputs")
    require(json.loads(pred)["input"]==sha(data) and (folder/STAGES[2]).read_bytes()==pred,"prediction")
    audit_files(folder/"work/in",json.loads(data)["files"],"bin")
    audit_files(folder/"work/out",json.loads(pred)["files"],"bin")
    data=reports({k:(g,t) for k,(_,g,t,_) in rows.items()},folder/"work/out",json.loads(pred)["files"],dev)
    manifest=encode(dict(id="E026",prediction=sha(pred),files={k:sha(b) for k,b in data.items()}))
    for name,raw in {**data,"receipt.json":manifest}.items():
        put(folder/"scores"/name,raw)
    return data


def replay(folder,dev):
    if dev:
        seed=DEV
    else:
        pinned()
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
    return grade(folder,seed,dev,raw)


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
    if task=="draw":
        put(folder/STAGES[0],commitment(seed,False))
    elif task=="prepare":
        begin(folder,seed,False)
    elif task=="solve":
        infer(folder,(HERE/STAGES[1]).read_bytes())
    elif task=="release":
        pred=(HERE/STAGES[2]).read_bytes()
        require(commitment(seed,False)==(HERE/STAGES[0]).read_bytes(),"commitment mismatch")
        audit_files(folder/"work/out",json.loads(pred)["files"],"bin")
        put(folder/STAGES[3],disclosure(seed,pred))
    else:
        data=grade(folder,seed,False,(HERE/STAGES[2]).read_bytes())
        print("grade",sha(data["summary.json"]))
        return
    require(pinned()==lock,"freeze changed")
    name=STAGES[position]
    print(task,name,sha((folder/name).read_bytes()))


if __name__=="__main__":
    require(len(sys.argv)==2 and sys.flags.isolated and sys.dont_write_bytecode,"use -I -B")
    main(sys.argv[1])
