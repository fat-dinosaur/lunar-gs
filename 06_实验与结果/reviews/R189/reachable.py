"""Which cross-width witnesses also occur among E036 parameterized predictions?"""
from argparse import ArgumentParser
import json

from support import (HERE, FAMILY, PIDS, boxes, cameras, check, corners, height_sets, np,
                     sha256, shifts)
from readings import history
from cross import target


def candidates(k,ex):
    """Direct enumeration of the possible original base labels for one anchor and height."""
    _,base=height_sets(k)
    for j,delta in enumerate(shifts()[:,ex["other_anchor"]]):
        h=ex["other_height"]-int(delta)/8
        if 8*h in base:
            yield [j,*FAMILY[j],h]


def run():
    cams=cameras()
    result=[]
    for row in json.loads((HERE/"cross.json").read_bytes())["results"]:
        k,w=row["k"],row["width"]
        _,book=history(k,192-w)
        collisions=[]
        examples=[]
        for i,c in enumerate(cams):
            ix,_,u,v=target(c,k,w,i)
            check(len(ix)==row["n"],"grid")
            ij=corners(u,v,boxes(k)[i]["bounds"])
            collisions.append(np.logical_or.reduce([book[i][2][pair] for pair in ij]))
            ex=row["examples"][i]
            check(ex["pid"]==PIDS[i],"product")
            choices=list(candidates(k,ex))
            examples.append(choices[0] if choices else None)
        both=collisions[0]|collisions[1]
        clear=[int(v) for v in (~both).sum(1)]
        common=int((~both.any(0)).sum())
        check(common>=row["common"] and min(np.subtract(clear,row["clear_per_candidate"]))>=0,
              "dictionary is a subset")
        result.append(dict(k=k,w=w,n=row["n"],clear=clear,common=common,
                           all_hit=int(both.all(0).sum()),examples=examples))
    for w in (64,128):
        scope=[r for r in result if r["w"]==w]
        print(w,sum(r["common"] for r in scope),sum(r["all_hit"] for r in scope),
              np.sum([r["clear"] for r in scope],axis=0))
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    b=(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"reachable.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(b)
    check(path.read_bytes()==b,"report")
    print("PASS",sha256(b).hexdigest())
