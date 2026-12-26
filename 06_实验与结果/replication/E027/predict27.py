"""E027 inference worker. Install only the listed modules in a fresh staging directory."""
import json
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","OMP_THREAD_LIMIT"):
    os.environ[key]="1"
os.environ["MKL_CBWR"]="AVX2"
os.environ["MKL_DYNAMIC"]="FALSE"
import numpy as np
import blind_linear_risk
import morph_linear

METHODS=("plane","full","signed","strict")
UPDATES=METHODS[1:]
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
    require(not p.is_symlink() and not p.is_junction(),"linked target")
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        require(p.is_file() and p.read_bytes()==b,"different existing file: "+p.name)
        return
    with p.open("xb") as f:
        f.write(b)


def audit_files(folder,receipt,kind):
    expected={k+"."+kind: v for k,v in receipt.items()}
    require(folder.is_dir() and not folder.is_symlink() and not folder.is_junction(),"folder")
    require({p.name for p in folder.iterdir()}==set(expected),"inventory mismatch")
    for name,v in expected.items():
        p=folder/name
        require(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==v,"detached hash "+name)


def validate(out,notes):
    require(set(out)==set(METHODS) and set(notes)==set(UPDATES),"methods")
    for a in out.values():
        require(a.shape==(65,65) and a.dtype==np.dtype("<f8") and np.isfinite(a).all(),"grid")
    for m in UPDATES:
        v=notes[m]
        names=(["low","anti","ring","hybrid","boost","detail","east_boost","waves"] if m=="full"
               else ["detail","boost","east_boost","x6","waves"])
        require(v["names"]==names and v["noise"]=="calibrated","dictionary or mode")
        lo,hi=v["interval"]
        require(0<=lo<=hi<=1,"calibration")
        w=v["weights"]
        lb=v["lb"]
        require(len(w)==len(names) and len(lb)==2 and all(type(x) in (float,int) and np.isfinite(x)
                for x in w+lb) and min(w)>=0 and sum(w)<=1+1.e-12,"weights")
        require(v["moved"] is any(w),"action")
        if v["moved"]:
            require(min(lb)>0,"risk")
        else:
            require(not any(lb) and np.array_equal(out[m],out["plane"]),"false stop")
        if m=="full":
            require("B_gain_lb_m" not in v and "amp_gain_lb_m" not in v,"extra commitment")
            continue
        require(v["goal"]==m and v["why"] in ("risk","alignment","gap","moved")
                and (v["why"]=="moved")==v["moved"] and (m=="strict" or v["why"]!="gap"),"goal")
        reason=("risk" if v["max_risk"]<1.e-8 else
                "alignment" if v["max_jump"]<=1.e-10 else
                "gap" if m=="strict" and v["max_gap"]<=1.e-10 else "moved")
        require(v["why"]==reason,"inconsistent stop reason")
        top,lower,gap=v["A_upper_m"],v["alignment_lb"],v["gap_lb"]
        require(abs(float(np.dot(v["slopes"][2],w))-lower)<=1.e-10,"signed slope")
        require(top>0 and v["B_gain_lb_m"]==lower/top,"alignment bound")
        if v["moved"]:
            require(min(lb)>=1.e-8 and lower>1.e-10 and gap is not None,"moving bounds")
            if m=="signed":
                require(v["amp_gain_lb_m"] is None,"unsigned promise")
            else:
                require(gap>1.e-10 and v["amp_gain_lb_m"]==min(lower,2*gap)/top,"amplitude bound")
        else:
            require(lower==0 and gap is None and v["amp_gain_lb_m"]==0,"stopped bounds")
    require(not notes["strict"]["moved"] or notes["signed"]["moved"],"nested action")
    for k in ("interval","names","slopes","waves","upper","energy_raw","A_upper_m"):
        require(notes["signed"][k]==notes["strict"][k],"different calibration "+k)


def pack(out,notes):
    validate(out,notes)
    return b"".join(out[k].tobytes(order="C") for k in METHODS)+encode({"notes":notes})


def unpack(payload):
    n=len(METHODS)*SIZE
    arr=np.frombuffer(payload[:n],dtype="<f8").reshape(len(METHODS),65,65)
    out=dict(zip(METHODS,arr,strict=True))
    doc=json.loads(payload[n:])
    require(pack(out,doc["notes"])==payload,"noncanonical receipt")
    return out,doc["notes"]


def infer(src):
    require(len(src)==2*SIZE,"input length")
    both=np.frombuffer(src,dtype="<f8").reshape(2,65,65)
    require(np.isfinite(both).all(),"input")
    y=both[0]
    base,full=blind_linear_risk.predict(y,noise="calibrated")
    out={"plane":base["plane"],"full":base["update"]}
    notes={"full":full}
    for goal in ("signed","strict"):
        trial,info=morph_linear.predict(y,noise="calibrated",goal=goal)
        require(trial["plane"].tobytes()==out["plane"].tobytes(),"different plane")
        notes[goal]=info
        out[goal]=trial["update"]
    return pack(out,notes)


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
    require(not ({"relief_fission.private","score27","score26","custody26","custody27","shape"} & set(sys.modules)),
            "owner or scorer reached inference")
    put(folder/"prediction.json",encode(dict(id="E027",input=pin,files=result)))


if __name__=="__main__":
    require(len(sys.argv)==2 and sys.flags.isolated and sys.dont_write_bytecode,"-I -B predictor <pin>")
    worker(HERE.parent,sys.argv[1])
