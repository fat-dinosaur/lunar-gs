"""Byte-level interoperability of public pure functions, evaluated on made-up values only."""
import ast
import csv
from io import StringIO
import json
from types import SimpleNamespace

from exercise import demo_gate
from r63base import HERE, blobs, encode, need, sha
from review63 import eligibility_digest
from r63gate import summary
from r63release import IMAGE_REV, STAGE


DELIVERY = "3bca963813c7170ae49fc007e3db63994a0cb404"
REGION = "b7c22a4f4682b3cec7603544239b3305ad25b180"
HORIZONTAL = "04_月球数据/eimmart_region/spots.csv"
FOLDER = "04_月球数据/aperture_delivery/"


def run():
    old = blobs(DELIVERY,[FOLDER+k+".py" for k in ("preflight","chain")])
    namespace = dict(need=need,digest=sha,json=json)
    for file,name in (("preflight","fingerprint"),("chain","frozen_mask")):
        node, = [n for n in ast.parse(old[FOLDER+file+".py"]).body
                 if isinstance(n,ast.FunctionDef) and n.name==name]
        exec(compile(ast.Module([node],[]),"<delivery "+name+">","exec"),namespace)
    spots = blobs(REGION,[HORIZONTAL])[HORIZONTAL]
    keys = [r["local_id"] for r in csv.DictReader(StringIO(spots.decode("utf-8-sig")))]
    roster = SimpleNamespace(points=[SimpleNamespace(local_id=k) for k in keys])
    digests = {}
    for strategy in ("none","all","odd"):
        eligible = {k:bool(i%2) if strategy=="odd" else strategy=="all" for i,k in enumerate(keys)}
        mask,expected = namespace["frozen_mask"](roster,dict(reversed(list(eligible.items()))))
        actual = eligibility_digest(keys,eligible)
        need(mask==eligible and expected==actual,"incompatible mask")
        digests[strategy] = actual
    gate = STAGE+"paired_gate.py"
    raw = blobs(IMAGE_REV,[gate])[gate]
    local = {}
    exec(compile(raw,gate,"exec"),local)
    cases = 0
    for ten in (False,True):
        for increased in range(11):
            for decreased in range(11-increased):
                row = demo_gate(ten)
                paired = increased>=9 and not decreased
                row["extension_pass"] = ten and paired
                row["paired_pass10"] = paired
                row["domains"]["common"].update(strict=increased,decreased=decreased,paired_pass=paired,
                                                 equal=10-increased-decreased)
                expected = local["verify"](row,row["prediction_sha256"])
                need(summary(row)==expected==dict(common6=True,common=ten and paired),
                     "incompatible eligibility")
                cases += 1
    return dict(synthetic_only=True,official_review=False,real_data_opened=False,
                image_release=IMAGE_REV,delivery_release=DELIVERY,gate_cases=cases,
                gate_sha256=sha(raw),delivery_source_sha256={k:sha(v) for k,v in old.items()},
                spots_sha256=sha(spots),eligibility=digests)


if __name__=="__main__":
    output = encode(run())
    path = HERE/"interfaces.json"
    if path.exists():
        need(output==path.read_bytes(),"changed external contract")
    else:
        with path.open("xb") as f:
            f.write(output)
    print(output.decode())
