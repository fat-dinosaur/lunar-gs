"""Controller for the single E022 settlement. No lookup of a custody location.

Run as an isolated script. The independent operator supplies the path, the
outside commitments and, only after reviewing the pending exact snapshot, a
second decision. The public verifier does not need any of these privileges.
"""
import argparse
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
ROOT = EX.parent
PHANTOMS = HERE.parent/"E022_phantoms"
INSPECT = ROOT/"local/external/E022/inspection"
OUT = ROOT/"local/external/E022/image_run/out"
SESSION = ROOT/"local/external/E022/settlement"
FREEZE = "07c2622f1310f4908e1fb411854e842463d6cc8241af2534849c2cdd10fe6eb2"
GATE = "09c871b5681ff506260564a3e15d85c974c00bc6b66006613f9600be681cd7e4"
JOB = "0be4145f22a8ce1adb541e0389f0ccf397745f24c184ae61d20a36e8794ae6c0"
CASES = "0624413cffd9f5b5ab1582ad220d84b30be0a5778c6f7a7764e291b15d199ea2"
PROOF = "b8ed7899e371f9334c912ffcb7c29366ef9614530d1b835106ebdcb055db20ae"
PUBLIC_CHECK = "ed2c60836733454bf52b79910e9bd54277b7c8828790409cf155cbca13e96e48"
CONTRACT = "7537589ef8c380543e3a87b7dbc83f55aebf66d21760af31c9437828b256de8d"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def pinned(path, expected):
    raw = path.read_bytes()
    need(sha(raw) == expected, "wrong pin "+path.name)
    return raw


def store(path, raw):
    with path.open("xb") as stream:
        need(stream.write(raw) == len(raw), "short write")
        stream.flush()
        os.fsync(stream.fileno())
    need(path.read_bytes() == raw, "readback")


R072 = {
    "__init__.py": "ae984c800ab3ee20a4c2c325e043debf953342b7a1934bdf6d02da480cde1cd0",
    "public.py": "cda3a0f64770acb6773750f212b4f566cdcb528762102011929b4f7b12984e74",
    "readback.py": "a13320437bcbdda5267d96c74844e81244442b3d71f71aa110b4266f27e94a89",
    "meter.py": "521c2e7d6e639c5bc4d0d2859722aff20fe2c2180910ab6d52abcf7d3794c1a4",
    "reconcile.py": "9cb4bcbd282e851066121865ee3b2f4f497dde32a36b6e78f3c3bdae2662c96f",
}
BUNDLE = {"summary.json", "horizontal.json", "channel.json", "strata.csv",
          "contrasts.csv", "audit.json", "report.md", "recount.json"}


def strict(raw):
    def pairs(items):
        result = dict(items)
        need(len(result) == len(items), "duplicate JSON key")
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: need(False, "nonfinite JSON"))


def independent():
    base = EX/"reviews/R072"
    for name, value in R072.items():
        pinned(base/name, value)
    import R072 as peer
    for mod in ("R072", "R072.public", "R072.readback", "R072.meter", "R072.reconcile"):
        name = "__init__.py" if mod == "R072" else mod.split(".")[1]+".py"
        need(Path(sys.modules[mod].__file__).resolve() == base/name, "R072 source")
    need(callable(peer.recount), "R072 entry")
    return peer.recount


def source_check():
    lock = json.loads(pinned(EX/"protocols/E022_sources.json", FREEZE))
    need(lock["scoring"]["review_contract_sha256"] == CONTRACT and
         lock["gate"]["summary_sha256"] == GATE, "contract")
    for files, n in [(lock["prediction"], 88), (lock["scoring"]["required"], 68)]:
        need(len(files) == n, "source quantity")
        for relative, expected in files.items():
            pinned(ROOT/relative, expected)
    pinned(ROOT/"05_算法代码/aperture_image/verify_public.py", PUBLIC_CHECK)
    pinned(PHANTOMS/"report/summary.json", GATE)
    return json.loads(pinned(PHANTOMS/"cases.json", CASES))


def published():
    from aperture_delivery.gate import FROZEN, ENGINE, OLD, source_lock
    from aperture_delivery import expected_prereg, fingerprint
    keys = set(FROZEN)
    for root in (ENGINE, OLD):
        for file in ("sources.json", "camera_sources.json"):
            payload = json.loads(pinned(ROOT/(root+file), FROZEN[root+file]))
            keys.update(payload["sha256_lf"])
            keys.update(payload.get("upstream_sha256_lf", {}))
    files = {k: (ROOT/k).read_bytes() for k in sorted(keys)}
    identity = source_lock(files)
    proof = expected_prereg()
    need(fingerprint(proof) == PROOF, "custody preregistration")
    expected = proof["sha256_lf"] | {"archive_plan.csv": proof["manifest_sha256_lf"]}
    for name, value in expected.items():
        parent = "eimmart_region" if name in ("spots.csv", "edges.csv") else "eimmart_rdr"
        key = "04_月球数据/"+parent+"/"+name
        files[key] = pinned(ROOT/key, value)
    need(len(files) == 56, "release set")
    return files, proof, identity


def verified(prediction, report_sha):
    from aperture_score import eligibility, metadata
    import review63
    import verify_public as vp

    for value, name in [(prediction, "prediction"), (JOB, "job")]:
        need((HERE/(name+".sha256")).read_bytes() == (review63.pin(value)+"\n").encode(), name)
    report = json.loads(pinned(INSPECT/"report.json", report_sha))
    need(review63.contract_sha256() == CONTRACT and report["scope"] == "ten" and
         report["prediction_sha256"] == prediction and report["freeze_sha256"] == FREEZE and
         report["job_sha256"] == JOB and report["gate_sha256"] == GATE and
         report["status"] == "unapproved" and report["n"] == 364 and
         report["synthetic_only"] is False, "R063 report")
    sealed = HERE/"sealed"
    support = vp.verify(sealed, prediction, JOB, FREEZE, pressure_root=OUT)
    manifest, rows = vp.c.read_seal(sealed, prediction)
    eligible = eligibility(rows)
    other = strict((INSPECT/"eligible.json").read_bytes())
    need(type(other) is dict and all(type(v) is bool for v in other.values()) and
         other == eligible and len(eligible) == 3374, "different independent masks")
    for k in ("eligible_count", "eligible_sha256"):
        need(metadata(rows, eligible)[k] == report[k], "R063 eligibility")
    tables = {r["binding"]["position"]["key"]: vp.pressure(OUT, r) for r in rows}
    need(len(rows) == len(tables) == len(manifest["records"]) == 364, "window count")
    return report, rows, eligible, tables, support


def await_decision(pending, encode):
    raw = encode(pending)
    store(SESSION/"pending.json", raw)
    print("REQUIRES OUTSIDE REVIEW", sha(raw), flush=True)
    signal = SESSION/"decision.sha256"
    until = time.monotonic()+1800
    while not signal.is_file():
        need(time.monotonic() < until, "no decision")
        time.sleep(1)
    decision = strict(pinned(SESSION/"decision.json", signal.read_text("ascii").strip()))
    need(decision["pending_sha256"] == sha(raw) and encode(decision["review"]) ==
         encode(dict(pending["review"], accepted=True)) and
         decision["snapshot_sha256"] == pending["snapshot_sha256"] and
         decision["target_sha256"] == pending["target"]["target_sha256"], "decision")
    return decision


def adjudicated(rows, records, tables, drill, recount):
    import review63
    import aperture_score as score
    need(type(records) is list and len(records) == 3374, "handoff")
    bundle = score.evaluate(rows, records, tables, primary_pass=True, extension=True)
    audit = score.audit(bundle)
    check = recount(rows, records, bundle)
    need(type(check) is dict and check["verified"] is True and check["schema"] == "E022.R072.1" and
         check["scope"] == audit["scope"] == "ten" and check["checks"]["strict_pairs"] == 10 and
         len(check["contrasts"]) == 10 and check["audit_sha256"] == sha(bundle["audit.json"]) and
         len(check["conclusions"]) == 4 and check["conclusions"] == audit["conclusions"],
         "independent recount")
    for k in ("eligible_sha256", "eligible_count", "receipts_sha256", "job_sha256"):
        need(audit[k] == drill[k] == check[k], "score binding")
    bundle["recount.json"] = review63.encode(check)
    need(set(bundle) == BUNDLE, "full in-memory bundle")
    return bundle


def finish(folder, bundle, authority):
    import review63
    need(set(bundle) == BUNDLE and set(p.name for p in folder.iterdir()) == {"authority.json"},
         "exclusive output")
    hashes = {k: sha(v) for k, v in bundle.items()}
    for k in sorted(bundle):
        store(folder/k, bundle[k])
    for k, value in hashes.items():
        pinned(folder/k, value)
    pinned(folder/"authority.json", authority)
    manifest = review63.encode(dict(files=hashes, authority_sha256=authority, trial="E022"))
    store(folder/"verified.part", manifest)
    (folder/"verified.part").rename(folder/"verified.json")
    return sha(manifest)


def settle(a, cases, files, proof, identity):
    from aperture_transport import preflight, location_id
    from aperture_delivery import fingerprint
    import review63
    import aperture_score as score
    recount = independent()

    p = strict(pinned(INSPECT/"outside.json", a.attestation))
    need(p["trial"] == "E022" and p["freeze_sha256"] == FREEZE and
         p["job_sha256"] == JOB and p["gate_sha256"] == GATE and
         p["local_sha256"] == location_id(a.custody) and p["engine_files_sha256"] == identity,
         "outside pins")
    for key, value in p["additional"].items():
        pinned(ROOT/key, value)
    report, rows, mask, tables, support = verified(p["prediction_sha256"], p["report_sha256"])
    encode = review63.encode
    need(encode(support) == pinned(INSPECT/"support.json", p["support_sha256"]), "support")
    drill = json.loads(pinned(INSPECT/"drill.json", p["drill_sha256"]))
    test = strict(pinned(INSPECT/"recount_drill.json", p["recount_drill_sha256"]))
    need(test["synthetic_only"] is True and test["sources"] == R072 and
         set(test["outputs"]) == BUNDLE and test["rehearsal_sha256"] == p["drill_sha256"],
         "independent calibration")
    need(drill["mode"] == "rehearsal_only" and set(drill) >= {"empty", "all"} and
         all(drill[k] == v for k, v in score.metadata(rows, mask).items()), "drill identity")
    registration = dict(trial="E022", engine="aperture_pair", scope="ten", freeze_sha256=FREEZE,
                        gate_sha256=GATE, prediction_sha256=p["prediction_sha256"],
                        review_contract_sha256=CONTRACT, cases=cases)
    SESSION.mkdir()
    ticket = preflight(a.custody, published=files, proof=proof, eligible=mask,
                       registration=registration, local_sha256=p["local_sha256"], freeze_sha256=FREEZE)
    target = ticket.target
    draft = review63.target_links(report, mask, target, report_sha256=p["report_sha256"],
                                  target_sha256=target["target_sha256"])
    inventory = ticket.inventory
    need(len(inventory) == 364 and sum(inventory.values()) == 226048 and
         target["engine_files_sha256"] == identity, "custody size or sources")
    pending = dict(target=target, review=draft, snapshot_sha256=ticket.snapshot_sha256,
                   inventory_sha256=fingerprint(inventory), attestation_sha256=a.attestation)
    permit = await_decision(pending, encode)
    need(source_check() == cases, "frozen sources changed")
    for key, value in p["additional"].items():
        pinned(ROOT/key, value)
    folder = SESSION/"aggregate"
    folder.mkdir()
    need(not list(folder.iterdir()) and shutil.disk_usage(folder).free > 512*1024**2,
         "new aggregate folder")
    authority = encode(dict(pending=pending, decision=permit))
    store(folder/"authority.json", authority)
    need(independent() is recount, "reviewer changed")
    # No files containing the supplied relative observations. Never retry or undo a claim.
    records = ticket.deliver(review=permit["review"], approval=permit["approval"],
                             target_sha256=permit["target_sha256"],
                             snapshot_sha256=permit["snapshot_sha256"],
                             approval_sha256=permit["approval_sha256"],
                             claim_sha256=permit["claim_sha256"])
    try:
        bundle = adjudicated(rows, records, tables, drill, recount)
    finally:
        del records
    digest = finish(folder, bundle, sha(authority))
    print("AUDITED", digest, flush=True)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("lint")
    rehearsal = sub.add_parser("rehearse")
    rehearsal.add_argument("prediction")
    rehearsal.add_argument("report")
    live = sub.add_parser("adjudicate")
    live.add_argument("custody", type=Path)
    live.add_argument("attestation")
    args = parser.parse_args()
    need(sys.flags.isolated and sys.dont_write_bytecode, "isolated Python required")
    cases = source_check()
    sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码"),
                    str(ROOT/"05_算法代码/aperture_image"), str(EX/"reviews/R063"), str(EX/"reviews")]
    files, proof, identity = published()
    if args.action == "lint":
        print(identity)
    elif args.action == "rehearse":
        import review63
        import aperture_score as score
        report, rows, mask, tables, support = verified(args.prediction, args.report)
        recount = independent()
        drill = score.rehearse(rows, tables, extension=True)
        substitute = score.substitute(mask, score.design()[1], "all")
        # Remove some non-origin nodes only. No access to the custody directory.
        for i, r in enumerate(substitute):
            if r["relative_mm"] and i % 5 == 2:
                r.update(relative_mm=None, reason="radius_missing")
        bundle = adjudicated(rows, substitute, tables, drill, recount)
        summary = dict(synthetic_only=True, sources=R072,
                       outputs={k: sha(v) for k, v in bundle.items()},
                       rehearsal_sha256=sha(review63.encode(drill)))
        store(INSPECT/"recount_drill.json", review63.encode(summary))
        store(INSPECT/"support.json", review63.encode(support))
        store(INSPECT/"drill.json", review63.encode(drill))
        print("REHEARSED", drill["eligible_count"], sha(review63.encode(drill)))
    else:
        settle(args, cases, files, proof, identity)


if __name__ == "__main__":
    main()
