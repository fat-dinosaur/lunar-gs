"""E025 inference worker. Install only the listed modules in a fresh staging directory."""
import json
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from guarded_detail import predict,window

METHODS=("raw","plane","global","gs_fine","gs_coarse","wiener","reuse","untaxed",
         "single","paired","guard","tent","calibrated","control")
SIZE=65*65*8


def require(x,reason):
    if not x:
        raise ValueError(reason)


def encode(x):
    return (json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def put(p,b):
    p=Path(p)
    require(not p.is_symlink(),"linked target")
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        require(p.is_file() and p.read_bytes()==b,"different existing file: "+p.name)
        return
    with p.open("xb") as f:
        f.write(b)


def pack(out,notes,region):
    require(set(out)==set(METHODS) and set(notes)==set(METHODS[6:]),"methods")
    return b"".join(np.asarray(out[k],dtype="<f8").tobytes(order="C") for k in METHODS)+encode(
        dict(notes=notes,region=region))


def unpack(b):
    size=SIZE*len(METHODS)
    z=np.frombuffer(b[:size],"<f8").reshape(len(METHODS),65,65)
    doc=json.loads(b[size:])
    require(np.isfinite(z).all() and list(sorted(doc))==["notes","region"],"invalid payload")
    out=dict(zip(METHODS,z,strict=True))
    require(pack(out,doc["notes"],doc["region"])==b,"noncanonical payload")
    return out,doc


def audit_files(folder,receipt,kind):
    expected={k+"."+kind: v for k,v in receipt.items()}
    require(folder.is_dir() and not folder.is_symlink(),"folder")
    require({p.name for p in folder.iterdir()}==set(expected),"inventory mismatch")
    for name,v in expected.items():
        p=folder/name
        require(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==v,"detached hash "+name)


def infer(src):
    require(len(src)==2*SIZE,"input length")
    y,z=np.frombuffer(src,"<f8").reshape(2,65,65)
    out,notes=predict(y,z)
    return pack(out,notes,window(y))


def worker(folder,pin):
    batch=(folder/"input.json").read_bytes()
    require(sha(batch)==pin,"input commitment")
    data=json.loads(batch)
    inputs=data["files"]
    require(set(inputs)=={f"{j:04d}" for j in range(len(inputs))} and len(inputs) in (48,768),"cases")
    audit_files(folder/"in",inputs,"bin")
    result={}
    for k,sig in sorted(inputs.items()):
        raw=(folder/"in"/(k+".bin")).read_bytes()
        require(sha(raw)==sig,"start")
        b=infer(raw)
        put(folder/"out"/(k+".bin"),b)
        result[k]=sha(b)
        if len(result)%96==0:
            print("predicted",len(result),flush=True)
    audit_files(folder/"out",result,"bin")
    require("relief_fission.private" not in sys.modules,"owner module reached inference")
    put(folder/"prediction.json",encode(dict(id="E025",input=pin,files=result)))


if __name__=="__main__":
    require(len(sys.argv)==2 and sys.flags.isolated and sys.dont_write_bytecode,"-I -B predictor <pin>")
    worker(HERE.parent,sys.argv[1])
