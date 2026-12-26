"""Compare unmodified 2147917 score functions against independent arithmetic.
No calls to the production design reader or delivery layer.
"""
from pathlib import Path
import sys
from unittest.mock import patch
import json
from fractions import Fraction as F

from synthetic import metadata,packet,frame,seal,JOB_SHA
from recount import (recount,wire,digest,score_seal,ORBIT,PAIRS,METHOD,THRESHOLD,decide)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ALG=ROOT/"05_算法代码"
PINS={
    "05_算法代码/jackson_image/contract.py":"dfff870f6a61017d9818d74d2b2c138d81ab3b5b5601fffa3ed8007c1092a96e",
    "05_算法代码/jackson_score/__init__.py":"5a0e64376196e27571d813114532f9c4640a44a9520e6dc657db80178463929f",
    "05_算法代码/jackson_score/population.py":"ffca4d3ba89865995f6b969473fc7ded91ede36cfccd53a7ba6ec94648482676",
    "05_算法代码/jackson_score/score.py":"d76e30d76f9c1d77c1b90b1143918fece389c38819ce4941249ab574997283e3",
    "06_实验与结果/protocols/E014.json":"2ebefad2630c4251f644235a8119ccfc60ca1e9d7f0e1d0dc6db83c8c7ede422",
    "06_实验与结果/protocols/E014_实施.md":"81dbc8f20200d6c265360057158ebbe3d29cf8d865e455370cb498aff06dfb61",
}
for source,pin in PINS.items():
    if digest((ROOT/source).read_text(encoding="utf-8-sig").encode())!=pin:
        raise ValueError("Use the reviewed 2147917 files: "+source)
sys.path.insert(0,str(ALG))
from jackson_score import population as pop, score as ref
from jackson_image import contract

if not __debug__:
    raise RuntimeError("do not disable checks")
assert Path(ref.__file__).resolve()==ALG/"jackson_score"/"score.py"
assert Path(contract.__file__).resolve()==ALG/"jackson_image"/"contract.py"
assert Path(pop.__file__).resolve()==ALG/"jackson_score"/"population.py"
assert tuple(ref.PAIRINGS)==PAIRS and pop.ORBITS==ORBIT and tuple(contract.METHODS)==METHOD


def evaluate(tables,rows,records,extension):
    # Only the CSV-provider function is replaced; even original population
    # validation and weight computation run on invented data.
    with patch.object(pop,"read",new=lambda name: tables[name]):
        trials,summary,strata=ref.score(rows,records,extension)
    assert len(trials)==10749 and len(strata)==1664
    return summary


def compare(case,tables):
    rows,records=packet(case,tables)
    order,edges=frame(tables)
    for r in rows:
        contract.verify_receipt(r,contract.binding(r["binding"]["position"],JOB_SHA))
    a=recount(rows,records,extension=True,order=order,expected_edges=edges)
    r=evaluate(tables,rows,records,True)
    exact=a["primary"]
    info=dict(coverage=exact["coverage"],orbits=exact["orbits"],
              available=a["domains"]["common6"]["available"],ten=a["domains"]["common"]["available"],
              exact_gain=exact["net_m"],float_gain=r["primary"]["net_m"],
              exact_leave_min=min(exact["leave_one_m"]),float_leave_min=r["primary"]["leave_one_min_m"],
              primary=[exact["passes"],r["primary"]["passes"]],
              reverse=[exact["reverse_passes"],r["primary"]["reverse_passes"]],
              secondary=[a["secondary"]["all_pass"],r["secondary"]["all_pass"]])
    mismatch=[]
    maxdiff=F()
    def number(v,q):
        nonlocal maxdiff
        maxdiff=max(maxdiff,abs(F(v)-q))
        assert abs(F(v)-q)<F(1,10**12)
    for k in ("common","common6"):
        aa=a["domains"][k]
        rr=r["groups"]["same_disc"][k]
        for field in ("original","available","predicted","available_mass","prediction_mass"):
            number(rr[field],aa[field])
        for name,service in aa["service5"].items():
            number(rr["methods"][name]["service5"],service)
        for name,scores in rr["pairs"].items():
            x,y=a["pairs"][name],scores["5"]
            for field in ("net_m","orbits","coverage","potential_low_m","potential_high_m"):
                number(y[field],x[field])
            for field in ("leave_one_m","orbit_gain_m","orbit_coverage"):
                for u,v in zip(y[field],x[field],strict=True):
                    number(u,v)
            for field in ("passes","reverse_passes"):
                if x[field]!=y[field]:
                    mismatch.append([name,field,x[field],y[field]])
    assert len(a["pairs"])==7 and len(r["secondary"]["flags"])==6
    for key,v in a["loss_to_common"].items():
        number(r["groups"]["same_disc"]["loss_to_common"][key],v)
    info.update(disagreements=mismatch,largest_abs_gap=float(maxdiff))
    if case in ("tie","lower","higher","decimal","loo"):
        short=recount(rows,records,extension=True,decimal=True)
        info["decimal_gain"]=short["primary"]["net_m"]
        info["decimal_pass"]=short["primary"]["passes"]
    if case=="full":
        files,pin=seal(rows)
        raw=wire(records)
        b=score_seal(files,raw,prediction_sha256=pin,job_sha256=JOB_SHA,
                     relative_sha256=digest(raw),extension=True,order=order,expected_edges=edges)
        assert b==a
        toggled=recount(rows,records,extension=False)
        inactive=evaluate(tables,rows,records,False)
        assert a["secondary"]["all_pass"] and r["secondary"]["all_pass"]
        assert not toggled["secondary"]["all_pass"] and not inactive["secondary"]["all_pass"]
        assert toggled["primary"]==a["primary"]
        info["extension_off_all_pass"]=False
        info["decoded_public_roundtrip"]=True
    if case in ("no_prediction","no_reference","only_point"):
        assert all(v==5 for d in a["domains"].values() for v in d["service5"].values())
        assert exact["coverage"]==0 and not exact["passes"]
    print(case,info["primary"],info["reverse"],info["secondary"],
          str(exact["net_m"])[:48],info["float_gain"],info["float_leave_min"],len(mismatch),flush=True)
    return info


def enumerate_availability():
    # 16 designed eligible edges of mass 1/32 each; all other edges unavailable.
    # Compare absent or present per orbit directly, all 2^16 distinct subsets.
    total=passed=author=0
    half=F(1,32)
    for mask in range(1<<16):
        mass=[half if mask&(1<<i) else 0 for i in range(16)]
        delta=[F(x,4) for x in mass]
        # Compute the sign and coverage using a uniform analytic subset sum.
        n=mask.bit_count()
        flag=n==16 and n*half>=F(1,2) and n*half/4>THRESHOLD and (n-1)*half/4>0
        actual=ref.flag(n*half,list(map(float,delta)),mass)["passes"]
        assert actual==flag
        if n in (0,1,15,16):
            assert decide(delta,mass)["passes"]==flag
        total+=1
        passed+=int(flag)
        author+=int(actual)
    return dict(masks=total,formula_pass=passed,scorer_pass=author)


CASES=("no_prediction","no_reference","only_point","full","arbitrary","lost_orbit",
       "six_only","drop_one","cap","reverse","tie","lower","higher",
       "tie_reverse","tie_secondary","loo","decimal")

def main():
    assert sys.argv[1:] in ([],["--record"])
    tables=metadata()
    report={name:compare(name,tables) for name in CASES}
    run=dict(cases=report,subsets=enumerate_availability())
    for case in ("tie","loo"):
        assert report[case]["primary"]==[False,True]
    assert report["tie_reverse"]["reverse"]==[False,True]
    assert report["tie_secondary"]["secondary"]==[False,True]
    assert report["lower"]["primary"]==[False,False] and report["higher"]["primary"]==[True,True]
    assert report["six_only"]["primary"]==[True,True] and report["six_only"]["ten"]==0
    assert report["lost_orbit"]["orbits"]==15 and report["lost_orbit"]["primary"]==[False,False]
    raw=(json.dumps(run,indent=2,sort_keys=True,default=str)+"\n").encode()
    dst=HERE/"comparison.json"
    if sys.argv[1:]==["--record"] and not dst.exists():
        with dst.open("xb") as out:
            out.write(raw)
    assert dst.read_bytes()==raw
    print(dst.name,digest(raw))


if __name__=="__main__":
    main()
