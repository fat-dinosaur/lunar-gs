"""Public E022 verification. Aggregate audit only. No observation or delivery imports."""
import csv
from fractions import Fraction as Q
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isclose
from pathlib import Path
import sys

from lunargs.records import EX, ROOT, RECORDS, digest, read_json, verify_record

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT/"05_算法代码")]
from tabular import put
from pressure22 import ASSET, FREEZE, JOB, PREDICTION, verify_asset, vp, need
import aperture_score as score

RESULTS = HERE/"settlement"
REVIEW = HERE/"review"
SEAL = HERE/"sealed"
PRESSURE = "28c3ff7b364e1148e3a47478ba06418b1ecdb6020c27708265afae0dffe41ff7"
AGGREGATE = "02358f071bceb859e4f330d0db3ee28ec795a1fd2e74ba3bba5cd798ec556cc8"
WITNESS = "e6d425b758fa57beff80a8a8d0aec5d547cd41dfaaaa68053742bd464efe7128"
PENDING = "5585f992756f5f34b9e4a4ab269ba14b5382e43ddb268a93c3cae40b2868ae2c"
DECISION = "02906391ef014ef222f4a6b2ad7f3a9f56cf1cc3cd157ca6c7e0c092695fbbb6"
CONSUMED = "a40861d5a25dc8f9d85fb590872419b63ed52c943d24e7068fc2c55419eb3b11"


def compact(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def ticket(fields):
    x = (json.dumps(fields, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
    return sha256(x).hexdigest()


def authorization(audit, rows):
    need(digest(REVIEW/"r063.json") == WITNESS and digest(HERE/"consumed.json") == CONSUMED,
         "witness or claim")
    witness = read_json(REVIEW/"r063.json")
    origin = read_json(RESULTS/"authority.json")
    pending, choice = origin["pending"], origin["decision"]
    need(ticket(pending) == PENDING == choice["pending_sha256"] and ticket(choice) == DECISION,
         "outside decision")
    target = dict(pending["target"])
    token = target.pop("target_sha256")
    need(token == compact(target) == choice["target_sha256"] and target["scope"] == "ten" and
         target["trial"] == "E022" and target["source_trial"] == "E020" and
         target["freeze_sha256"] == FREEZE and target["prediction_sha256"] == PREDICTION and
         target["gate_sha256"] == digest(HERE.parent/"E022_phantoms/report/summary.json") and
         target["admission"]["paired_sha256"] == compact(read_json(HERE.parent/"E022_phantoms/cases.json")) and
         target["admission"]["six_passed"] and target["admission"]["ten_passed"], "trial identity")
    review, approval = choice["review"], choice["approval"]
    claim = read_json(HERE/"consumed.json")
    need(all(x["trial"] == "E022" and x["target_sha256"] == token for x in (approval, review, claim))
         and review == dict(pending["review"], accepted=True) and review["report_sha256"] == WITNESS and
         review["review_contract_sha256"] == target["review_contract_sha256"] ==
         witness["review_contract_sha256"] and choice["snapshot_sha256"] == pending["snapshot_sha256"]
         and approval["review_sha256"] == compact(review) and
         approval["authorized"] == "one_fixed_relative_delivery" and
         choice["approval_sha256"] == compact(approval) == claim["approval_sha256"] and
         target["packet_set_sha256"] == approval["packet_set_sha256"] == claim["packet_set_sha256"] ==
         digest(ROOT/"04_月球数据/eimmart_rdr/archive.csv") and claim["consumed"] is True and
         compact(claim) == CONSUMED == choice["claim_sha256"], "approval chain")
    meta = score.metadata(rows, score.eligibility(rows))
    need(len(rows) == witness["n"] == review["windows"] == 364 and not witness["synthetic_only"] and
         witness["public_mirror"] and witness["status"] == "unapproved" and
         witness["job_sha256"] == JOB and witness["prediction_sha256"] == PREDICTION and
         all(meta[k] == audit[k] for k in ("protocol_sha256", "receipts_sha256", "job_sha256")) and
         all(meta[k] == audit[k] == target[k] == witness[k] for k in ("eligible_sha256", "eligible_count")),
         "record population or mask")
    sensor = read_json(REVIEW/"after.json")
    need(sensor["prediction_sha256"] == PREDICTION and sensor["job_sha256"] == JOB and
         dict(sensor, prediction_sha256=None) == read_json(REVIEW/"receiptsB.json") and
         sensor["projections"] == 728, "camera recheck")


def csvrows(data):
    return list(csv.DictReader(StringIO(data.decode("utf8")), strict=True))


def close(x, y):
    need(isclose(float(x), float(y), rel_tol=5e-13, abs_tol=2e-13), "stratum recomposition")


def reduction(cfg, contrasts, strata, q):
    """Use the independent exact settlement and reaggregate printed orbital strata."""
    need(len(contrasts) == len(q["contrasts"]) == 10 and len(strata) == 1352, "strata")
    subset = {(a["mask"], a["method"], int(a["orbit"])): a for a in strata
              if a["kind"] == "same" and a["readout"] == "disc"}
    expected = cfg["orbits"]
    flags = []
    for design, row, audit in zip(cfg["contrasts"], contrasts, q["contrasts"], strict=True):
        need(all(design[k] == row[k] == audit[k] for k in ("candidate", "comparator", "mask")),
             "comparison order")
        a, b = ([subset[row["mask"], row[key], o] for o in expected] for key in ("comparator", "candidate"))
        need(len(a) == 13 and all(all(x[k] == y[k] for k in ("available", "predicted", "original", "coverage"))
                                    for x, y in zip(a, b)), "common support")
        for field in ("original", "available", "predicted"):
            need(sum(int(x[field]) for x in a) == int(row[field]) == audit[field], "mass")
        present = sum(int(x["available"]) > 0 for x in a)
        mass = Q(audit["coverage"])
        close(fsum(float(x["coverage"]) for x in a)/13, mass)
        for m in (1, 5, 20):
            key = "service"+str(m)
            delta = [float(x[key])-float(y[key]) for x, y in zip(a, b)]
            total = fsum(delta)
            close(total/13, row["cap"+str(m)+"_m"])
            if m == 5:
                diffs = [(total-v)/12 for v in delta]
                close(min(diffs), Q(audit["leave_min_m"]))
                close(max(diffs), Q(audit["leave_max_m"]))
        gain = Q(audit["net_m"])
        need(gain == Q(row["exact_net_m"]) == Q(audit["before_m"])-Q(audit["after_m"]) and
             present == audit["orbits"], "exact net")
        ready = mass >= Q(1, 2) and present == 13
        pro = ready and gain > Q(1, 100) and Q(audit["leave_min_m"]) > 0
        anti = ready and -gain > Q(1, 100) and Q(audit["leave_max_m"]) < 0
        need(pro is audit["passes"] and anti is audit["reverse_passes"] and
             str(pro) == row["passes"] and str(anti) == row["reverse"], "threshold")
        flags.append((pro, anti))
    return dict(primary=flags[0][0], primary_reverse=flags[0][1],
                secondary=all(pos for pos, _ in flags[1:7]),
                traditional=all((flags[7][1], flags[8][0], flags[9][1], flags[5][1])))


def public(cfg):
    score.validate_protocol(cfg)
    need(digest(RESULTS/"verified.json") == AGGREGATE, "settlement signature")
    final = read_json(RESULTS/"verified.json")
    need(digest(RESULTS/"authority.json") == final["authority_sha256"] and
         all(digest(RESULTS/k) == v for k, v in final["files"].items()), "final files")
    files = {k: (RESULTS/k).read_bytes() for k in final["files"] if k != "recount.json"}
    audit = score.audit(files)
    q = read_json(RESULTS/"recount.json")
    need(q["verified"] is True and q["audit_sha256"] == final["files"]["audit.json"] and
         q["receipts_sha256"] == audit["receipts_sha256"] and q["job_sha256"] == JOB, "R072")
    support = vp.verify(SEAL, PREDICTION, JOB, FREEZE)
    need(support == dict(read_json(REVIEW/"support.json"), pressure_checked=False), "support")
    rows = vp.c.read_seal(SEAL, PREDICTION)[1]
    authorization(audit, rows)
    if ASSET.exists():
        verify_asset(ASSET, PRESSURE, rows)
        print("Checked 364 prediction-only shift tables")
    else:
        print("Optional pressure22.zip absent. Committed array identities only.")
    contrasts = csvrows(files["contrasts.csv"])
    flags = reduction(cfg, contrasts, csvrows(files["strata.csv"]), q)
    need(flags == audit["conclusions"] == q["conclusions"], "independent reduction")
    print("Aggregate verification only. No point-level observations or refitting.")
    return files


def replay(cfg, target):
    verify_record(RECORDS/"E022")
    files = public(cfg)
    target = Path(target)
    put(target/"trials.csv", files["contrasts.csv"])
    put(target/"summary.json", files["summary.json"])
    return csvrows(files["contrasts.csv"]), json.loads(files["summary.json"])


if __name__ == "__main__":
    public(read_json(EX/"protocols/E022.json"))
