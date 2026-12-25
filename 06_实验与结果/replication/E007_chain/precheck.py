"""R023 independent pre-claim guard. Input is public predictions. No sensor or measurement I/O."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"05_算法代码/external"))
from accept_track import verify, PUBLISHED, LOCK, load, digest, sha, encoded, METHODS
from score_track import stats
from storage import csv_bytes

CONTRACT = "700088dd453e4056fa4a161cab425883f6e661087037d22631382387236104e1"
JOB = "cd4a32a3b0f02adcfe44f73d4a4c4189f26a6a41b2218ea342387d6fb193ae49"
UPDATES = ("prior","gs","inverse","joint")
MAPS = set(METHODS) | {"common","fixed","raw","peak","gap","plane_offset_es","residual_init_m","images","slopes"}
MAPS.update(k+"_inside" for k in ("stereo", *UPDATES))
MAPS.update(k+suffix for k in UPDATES for suffix in ("_valid","_usable","_coverage"))


def check_result(r, maps):
    common, native = r["estimands"], r["native_support"]
    if any(type(x) is not dict for x in (common,native,maps)):
        raise ValueError("three payloads must be dictionaries")
    if r["status"] != "ok":
        if common or maps or native:
            raise ValueError("unexpected result on failure")
        return
    if set(maps) != MAPS or len(maps) != 32 or set(native) != set(METHODS):
        raise ValueError("incomplete map roles")
    a, b = common["common"], common["fixed"]
    for k in METHODS:
        c = a[k]
        for alt in (b[k],native[k]):
            if c["n"] > alt["n"] or c["clearance_m"] > alt["clearance_m"]+1.e-12:
                raise ValueError("non-monotone domain")
            for label in ("nominal40","guard40"):
                if c[label] and not alt[label]:
                    raise ValueError("non-monotone support")
        if r["counts"]["common"] > r["counts"]["fixed"]:
            raise ValueError("counts")
        if c["guard40"] and not c["nominal40"]:
            raise ValueError("protected implies nominal")


def synthetic(entries):
    ref = []
    for i,(b,_) in enumerate(entries):
        x = b["position"]
        ref.append(dict(day=x["date"],row=int(x["row"]),height_m=(i*7919)%12007-6003,tilt_deg=0.,
                        issues=[],state_verified=True,state_notices=[],status_next=True
                        if i not in (52,105,153) else None,flags_next=[]))
    summaries = {}
    for name in ("complete","no_reference","last_day_missing","state_unknown"):
        q = deepcopy(ref)
        for y in q:
            if name=="no_reference" or name=="last_day_missing" and y["day"]=="20080326":
                y.update(height_m=None,issues=["elevation_blank"])
            elif name=="state_unknown":
                y.update(state_verified=False,status_next=None)
        rows, result = stats(entries,q)
        if len(rows)!=924 or len({(r["id"],r["method"]) for r in rows})!=924:
            raise ValueError("trial export")
        if name in ("no_reference","last_day_missing") and result["point"]["equal_pass_mae_m"]["gs"] is not None:
            raise ValueError("renormalized")
        summaries[name] = dict(n=len(rows),csv_hash=sha(csv_bytes(rows)),summary_hash=sha(encoded(result)))
    return summaries


def examine(pin):
    if digest(LOCK)!=CONTRACT:
        raise ValueError("unregistered revision")
    entries,job=verify(pin)
    if job!=JOB:
        raise ValueError("unregistered job")
    for i,(_,r) in enumerate(entries,1):
        check_result(r,load(PUBLISHED/f"{i:03d}.json")["maps"])
    return dict(id="E007", stage="post-prediction/pre-claim", references="synthetic only",
                pass_count=3, keys=len(entries), prediction_sha256=pin, job_sha256=job,
                freeze_sha256=CONTRACT, script_sha256=digest(__file__), checks=synthetic(entries))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("prediction_sha256")
    output=examine(cli.parse_args().prediction_sha256)
    evidence=Path(__file__).with_name("precheck.json")
    data=encoded(output)
    if evidence.exists():
        if data!=evidence.read_bytes():
            raise ValueError("not bit exact")
    else:
        with evidence.open("xb") as f:
            f.write(data)
    print("synthetic post-prediction checks passed", sha(data))
