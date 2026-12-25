"""Validate an E006 rerun against the sealed first run, including the full local tensor cache."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"05_算法代码/src"))
from lunargs.records import RECORDS, read_json, verify_record, encode, digest


def require(cond,what):
    if not cond:
        raise ValueError(what)


def compare(folder):
    source=RECORDS/"E006"
    first=verify_record(source)
    other=read_json(folder/"manifest.json")
    changed={k for k in first if first[k]!=other[k]}
    require(changed.issubset({"revision","run"}) and set(first)==set(other),"manifest change")
    before,after=first["run"],other["run"]
    require(set(before)==set(after) and all(before[k]==after[k] for k in before if k!="fit_seconds"),
            "run mismatch")
    same={}
    for fname in ("sealed.json","trials.csv","summary.json"):
        require((folder/fname).read_bytes()==(source/fname).read_bytes(),"changed "+fname)
        same[fname]=digest(source/fname)
    ledger=read_json(source/"sealed.json")["bundles"]
    require(len(ledger)==256,"missing entries")
    count=size=0
    for key,entry in ledger.items():
        hashes=dict(entry["hashes"],images=entry["images"])
        with np.load(folder/"bundles"/(key+".npz"),allow_pickle=False) as pack:
            require(json.loads(str(pack["meta"]))==entry,"bundle identity")
            require(set(pack.files)==set(hashes)|{"meta","times"} and len(pack.files)==29,"fields")
            for col,expected in hashes.items():
                val=np.ascontiguousarray(pack[col])
                h=sha256(encode([list(val.shape),val.dtype.str]).encode())
                h.update(val.tobytes())
                require(h.hexdigest()==expected,(key,col))
                count+=1
                size+=val.nbytes
    lines=(folder/"run.log").read_text(encoding="utf-8-sig").splitlines()
    require(lines[0]=="evaluation 256 bundles "+after["signature"] and
            lines[-2].startswith("E006 8192 records ") and lines[-1]=="summary and rows verified",
            "incomplete reproduction log")
    entries=[s.split() for s in lines[1:-2]]
    require(len(entries)==256 and all(a[0]==str(i) and a[1]=="256" and a[4]=="new"
            for i,a in enumerate(entries,1)) and {a[2] for a in entries}==set(ledger),"not fresh")
    return dict(study="E006",scope="fresh training on the same device and software stack",
                first_revision=first["revision"],revision_at_export=other["revision"],
                arrays=count,numeric_bytes=size,rows=other["rows"],bundles=len(ledger),
                fresh=len(entries),identical_sha256=same,training_seconds=after["fit_seconds"],
                metadata_exceptions=["revision","run.fit_seconds"],device=after["card"],
                torch=after["torch"],cuda=after["cuda"],rerun_manifest=digest(folder/"manifest.json"),
                rerun_log=digest(folder/"run.log"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--record",action="store_true")
    a=p.parse_args()
    record=compare(a.folder)
    if a.record:
        with (HERE/"replay.json").open("xb") as f:
            f.write(encode(record).encode())
    print(encode(record))
