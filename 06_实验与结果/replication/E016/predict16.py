"""Isolated E016 predictor. No truth, seed, scoring code, or repository required."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from paired_batch import verify_inputs
from paired_batch.public import archive, require, encode, sha
from guarded_relief import OUTPUTS


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(path.read_bytes()==data,"replay differs")
        return
    temp=path.with_name(path.name+".part")
    offset=0
    if temp.exists():
        raw=temp.read_bytes()
        require(data.startswith(raw),"partial output mismatch")
        offset=len(raw)
    with temp.open("ab" if offset else "wb") as f:
        f.write(data[offset:])
    require(temp.read_bytes()==data,"failed write")
    temp.rename(path)


def output(raw):
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        require(tuple(f.files)==tuple(sorted(OUTPUTS)),"missing outputs")
        maps={name:f[name] for name in OUTPUTS}
    require(all(x.shape==(33,33) and x.dtype==np.dtype("<f8") and
                np.isfinite(x).all() for x in maps.values()),"failed or incomplete prediction")
    require(archive(**maps)==raw,"output not canonical")
    return maps


def load_data(path,pin):
    raw=path.read_bytes()
    require(sha(raw)==pin,"identity changed")
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        return f["codes"],f["initial_m"]


def source(root):
    return {p.relative_to(root).as_posix():sha(p.read_bytes())
            for p in sorted(root.rglob("*.py"))}


def verify(root,job_pin):
    raw=(root/"job.json").read_bytes()
    require(sha(raw)==job_pin and not root.is_symlink(),"unexpected job")
    job=json.loads(raw)
    require(set(job)=={"schema","dev","image_pin","prediction","constructed_nonempty"}
            and job["schema"]=="E016.isolated.1" and job["constructed_nonempty"] is True
            and type(job["dev"]) is bool, "wrong approval")
    require(source(root)==job["prediction"],"code mismatch")
    ids=verify_inputs(root/"images",job["image_pin"],dev=job["dev"])
    require(set(p.name for p in root.iterdir())<=
            {"images","output","job.json","code","prediction.json","prediction.json.part"},
            "unexpected inputs")
    allowed={i+".npz" for i in ids}
    if (root/"output").is_dir():
        require(all(p.name in allowed or (p.name.endswith(".part") and p.name[:-5] in allowed)
                    for p in (root/"output").iterdir()),"extra prediction")
    keys=json.loads((root/"images/manifest.json").read_bytes())
    return job,ids,keys


def solve(root,pin,worker,workers):
    job,ids,keys=verify(root,pin)
    require(0<=worker<workers<=8 and not (root/"prediction.json").exists(),"wrong worker")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    from guarded_relief import predict
    for j in range(worker,len(ids),workers):
        k=ids[j]
        codes,z=load_data(root/"images"/(k+".npz"),keys[k])
        out=root/"output"/(k+".npz")
        if out.exists():
            maps=output(out.read_bytes())
            require(np.array_equal(maps["initial"],z),"resumed on different input")
            continue
        maps=predict(codes,z,verified_nonempty=job["constructed_nonempty"])
        require(sha(archive(codes=codes,initial_m=z))==keys[k],"mutated input")
        blob=archive(**maps)
        checked=output(blob)
        require(np.array_equal(checked["initial"],z),"wrong initial")
        put(out,blob)
        if (j//workers)%16==0:
            print("saved",k,flush=True)
    require(source(root)==job["prediction"],"source changed during prediction")


def ledger(root,pin):
    job,ids,keys=verify(root,pin)
    require({p.name for p in (root/"output").iterdir()}=={k+".npz" for k in ids},
            "partial predictions")
    entries={}
    for k in ids:
        raw=(root/"output"/(k+".npz")).read_bytes()
        x=output(raw)
        _,z=load_data(root/"images"/(k+".npz"),keys[k])
        require(np.array_equal(x["initial"],z),"wrong initial")
        entries[k]=sha(raw)
    return encode(dict(schema="E016.prediction.1",job_sha256=pin,
                       image_sha256=job["image_pin"],dev=job["dev"],predictions=entries))


def main():
    p=ArgumentParser(allow_abbrev=False)
    p.add_argument("pin")
    p.add_argument("action",choices=("predict","seal","verify"))
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    require(Path.cwd().resolve()==root and sys.dont_write_bytecode,"wrong isolation")
    if args.action=="predict":
        solve(root,args.pin,args.worker,args.workers)
    else:
        raw=ledger(root,args.pin)
        if args.action=="seal":
            put(root/"prediction.json",raw)
        require((root/"prediction.json").read_bytes()==raw,"bad prediction")
        print("prediction",sha(raw))


if __name__=="__main__":
    main()
