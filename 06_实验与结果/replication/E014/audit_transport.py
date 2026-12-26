"""Prove the extent of the E014 rehearsal repair and check synthetic support."""
from pathlib import Path
from fractions import Fraction
from types import SimpleNamespace

from jackson_image.contract import sha, encode, require
from jackson_score import one_delivery as original, test_score
from jackson_score.lock import STORE, REVIEW, SEAL, published_set, read
from jackson_score.population import public, observations
from rehearsal14 import rehearse

HERE=Path(__file__).resolve().parent
PIN="72c1ed873a874f37927100144b92c4cec20f476d2fb6836b6e5c81445d6a2488"
REHEARSAL="0487a28f3be63fefdebb157fd328ba81b61fc11f7f5af0bd24555e3bf697d223"


def bind_correction(args,fn):
    require(HERE==STORE and args.prediction==PIN and Path(fn.__code__.co_filename).resolve()==
            STORE/"rehearsal14.py","unbound supplement")
    controller=Path(original.__file__).read_bytes()
    tests=Path(test_score.__file__).read_bytes()
    require(sha(controller)=="fb185e175bfd6497facc647732da94c49f445b000781467ecab13e88320107fb"
            and sha(tests)=="bb87ac637c064eb21ae56bae1b74002451fa2b2f8af13595bd88d1906baae38d",
            "different frozen files")
    wanted=controller.replace(b"from .population import",b"from jackson_score.population import")
    wanted=wanted.replace(b"from .lock import",b"from jackson_score.lock import")
    wanted=wanted.replace(b"from .test_score import rehearse",
                          b"from rehearsal14 import rehearse\nfrom audit_transport import bind_correction")
    wanted=wanted.replace(b"    args=p.parse_args()",
                          b"    args=p.parse_args()\n    bind_correction(args, rehearse)")
    require(wanted==(HERE/"delivery14.py").read_bytes(),"unexpected transport edit")
    frozen=tests[tests.index(b"def rehearse(rows):"):tests.index(b"class TestService")].rstrip()
    edited=(HERE/"rehearsal14.py").read_bytes()
    require(sha(edited)=="cea8fb130a6cc5a02f00d627e5f1a476a79a3cebf571d8f28fe00be41ad553aa"
            and edited[edited.index(b"def rehearse(rows):"):].rstrip()==frozen.replace(
                b"index[w]+=int(ok)",b"index[w]=index.get(w,0)+int(ok)"),"non-minimal correction")
    check=HERE/"rehearsal_exact.json"
    require(sha(check.read_bytes())==REHEARSAL,"exact rehearsal changed")
    if args.action=="deliver":
        published_set(args.signed,[HERE/"delivery14.py",HERE/"rehearsal14.py",
                                   HERE/"repair.md",HERE/"audit_transport.py",
                                   REVIEW/"review.json",check,HERE/"repair_checks.json"])


def check():
    bind_correction(SimpleNamespace(prediction=PIN,action="test"),rehearse)
    old=[]
    for full in (False,True):
        rows,_=test_score.fixture(full)
        try:
            test_score.rehearse(rows)
        except KeyError as err:
            require(err.args==("876-19-1",),"unexpected failure")
            old.append(err.args[0])
        else:
            raise AssertionError("original failure not reproduced")
        result=rehearse(rows)
        for mode,groups in result.items():
            for key,domains in groups.items():
                total=4202 if key.startswith("same") else 6547
                for item in domains.values():
                    n=total if full and mode=="all" else 0
                    require(item==dict(n=n,coverage=n/total),"artificial mismatch")
    _,rows=public(SEAL,PIN)
    actual=rehearse(rows)
    exact=read(HERE/"rehearsal_exact.json")
    beams,eligible,order,edges=observations(rows)
    # Independently sum all 24 mode/category/readout/domain cases.
    count=0
    for mode,groups in actual.items():
        for key,domains in groups.items():
            kind,readout=key.split("_")
            for d,item in domains.items():
                used=[e for e in edges if e.kind==kind and mode=="all"
                      and all(eligible[k] and beams[k][d][readout+"_full"] for k in (e.a,e.b))]
                mass=sum((Fraction(1,e.denominator) for e in used),Fraction())
                require(item==dict(n=len(used),coverage=float(mass)),"edge accounting")
                if key=="same_disc" and d in ("common","common6"):
                    x=exact["artificial_all_eligible" if mode=="all" else "artificial_empty"][d]
                    require(x["available"]==len(used) and x["available_mass"]==float(mass),
                            "R046 synthetic mismatch")
                count+=1
    require(count==24 and len(order)==3148,"test count")
    return dict(study="E014",prediction_sha256=PIN,original_KeyError=old,all_cases_checked=count,
                synthetic_sha256=sha(encode(actual)),rational_rehearsal_sha256=REHEARSAL)


if __name__=="__main__":
    from jackson_score.lock import put
    print("checks",put(HERE/"repair_checks.json",encode(check())))
