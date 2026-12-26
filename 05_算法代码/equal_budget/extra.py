"""Separate sensitivity calculation. Recheck the old seven alternatives in the same pass."""
from bootstrap import HERE
from fractions import Fraction as Q
import json
import hashlib
import sys
import numpy as np
from equal_budget import _compare, METHODS
from equal_budget.bounds import bellec, calibration, dictionary, margins, need
from batch import test, run, match


C = 50./19.
EXTRA = ("sharp_fixed","sharp")


def combined(v,screen,lo,hi):
    out = margins(v,screen,lo,hi)
    blocks,_,fro,_ = dictionary()
    a,_,_,tr,bb,_,_ = calibration(screen)
    op = np.sqrt(np.stack([blocks[0,0],blocks[1,1]]))
    betas = [bb,np.maximum(np.maximum(1.e-12,op),np.sqrt(fro/(2*C*a)))]
    for key,beta in zip(EXTRA,betas,strict=True):
        # Only the prefactor 7.5*a in bellec() changes. The budget still uses a.
        out[key] = bellec(beta,tr,v,blocks,C*a/7.5,lo,hi)
        need(np.isfinite(out[key]).all(),"non-finite extra fee")
    need(np.all(out["sharp_fixed"]<=out["bellec"]+1.e-10),"pure constant order")
    return out


def all_versions(y, *, noise="calibrated"):
    return _compare(y,noise,combined)


def split(report):
    extra = {}
    for key in ("by_setting_regime_margin_variant","post_disclosure_votes"):
        if key not in report:
            continue
        data = report[key]
        extra[key] = {k:data.pop(k) for k in list(data) if k.split("/")[-2] in EXTRA}
    report["rows"] -= sum(r["n"] for r in extra["by_setting_regime_margin_variant"].values())
    return extra


def main(mode):
    # Rational lower bound for log(1+6k).
    z = Q(57,157)
    bound = 2*sum(z**(2*j+1)/(2*j+1) for j in range(5))
    need((1+z)/(1-z)==1+6*Q(19,100) and bound>Q(76,100),"constant")
    checks = test()
    result = {"constant":"50/19","log_floor":str(bound)}
    for name in ("dev","disclosed"):
        report = run(name,all_versions,len(METHODS)+len(EXTRA),checks)
        result[name] = split(report)
        old = (HERE/(name+".json")).read_bytes()
        match(json.loads(old),report)
        print("unchanged",name,report["rows"],hashlib.sha256(old).hexdigest(),flush=True)
    for k,row in result["disclosed"]["post_disclosure_votes"].items():
        print(k,row["votes"],row["useful"],row["both_votes"])
    target = HERE/"extra.json"
    if mode=="--record":
        with target.open("xb") as stream:
            stream.write((json.dumps(result,indent=2,allow_nan=False)+"\n").encode("ascii"))
    match(result,json.loads(target.read_bytes()))
    print("verified",target.name,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=="__main__":
    need(sys.argv[1:] in (["--record"],["--check"]),"extra.py --record|--check")
    main(sys.argv[1])
