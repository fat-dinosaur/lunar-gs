"""Propose strict column certificates via a transposed margin game."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scan as m
import json
import numpy as np

data=json.loads((m.HERE/"proposal.json").read_text())
out={}
for tag,sides in data.items():
    mm,R=tag.split("_")
    out[tag]=[]
    for west,side in zip((True,False),sides,strict=True):
        A,B,idx,dx,err=m.build(int(mm)/1000,west,float(R))
        g=side["guess"]
        for guard in (3e-5,.00015,.0005):
            _,_,_,y,_,margin=m.test(A.T.tocsr(),B.T.tocsr(),not west,-(g+guard))
            if margin>1e-7:
                break
        assert margin>1e-7
        y=np.rint(y*1e10).astype(np.int64)
        out[tag].append(y.tolist())
        print(tag,west,margin,len(y),np.count_nonzero(y),flush=True)
if sys.argv[1:]==["--create"]:
    with (m.HERE/"dual.json").open("x",encoding="ascii",newline="\n") as f:
        f.write(json.dumps(out,separators=(",",":"))+"\n")
