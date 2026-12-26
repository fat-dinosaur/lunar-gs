"""Development-only power diagnostics, no extra simulations or action choices."""
import sys
import csv
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from development import rf,gram,inner,HERE
from guarded_detail.segments import window
from guarded_detail.operators import base
from morph_linear import energy
from morph_linear.screen import interval


def run():
    for g in range(4):
        for scene in rf.generate(bytes(range(32)),g):
            t=int(scene["regime"]=="stress")
            y=scene["y"]
            b=base(y)
            truth=inner(scene["x"],gram(scene["x"]))
            for mode,(lo,hi) in [("known",(t,t)),("original",window(y)),("active",interval(y))]:
                value=energy.lower(y,lo,hi)
                result=dict(group=g,family=scene["family"],regime=scene["regime"],mode=mode,
                            lo=lo,hi=hi,base_power=inner(b,gram(b)),true_power=truth,
                            full_005=value-math.log(energy.COST/.005)/energy.LEVEL,full_01=value)
                for kind in energy.SUBS:
                    result[kind]=energy.projected(y,lo,hi,kind)
                yield result


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("power_check.py --record|--check")
    rows=list(run())
    assert len(rows)==96
    for mode in ("known","original","active"):
        group=[row for row in rows if row["mode"]==mode]
        for field in ("full_005","full_01",*energy.SUBS):
            print(mode,field,"above plane power",sum(r[field]>r["base_power"] for r in group),
                  "above truth",sum(r[field]>r["true_power"] for r in group))
    path=HERE/"power.csv"
    if sys.argv[1]=="--record":
        with path.open("x",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with path.open("r",encoding="ascii",newline="") as f:
            for old,new in zip(csv.DictReader(f),rows,strict=True):
                assert list(old)==list(new)
                for key,v in new.items():
                    if isinstance(v,(str,int)):
                        assert old[key]==str(v)
                    else:
                        assert abs(float(old[key])-v)<1.e-12
        print("numeric match")
