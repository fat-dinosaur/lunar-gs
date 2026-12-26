"""E007 public replay and aggregate export. This module never opens science files."""
import json
import re
from pathlib import Path
import sys
from storage import ROOT, HERE, EX, digest, encoded, load, sha
from accept_track import POST, PUBLISHED, WITNESS, LOCK, verify, witness
from compare_track import combine, trial_rows, summarize, CONTROLS

sys.path.insert(0, str(ROOT/"05_算法代码/src"))
sys.path.insert(0, str(ROOT/"01_基础知识/track_robustness"))
from track_sensitivity import sensitivity
from lunargs.records import config, write_result, close_tree
from fingerprints import roster, decoder


def stats(entries, reduced):
    rows = combine(entries, reduced)
    summary = summarize(rows, sensitivity)
    for k in CONTROLS:
        for m, q in (("point","point"), ("edge","difference")):
            a = summary[q]["equal_pass_gain_m"][k]
            r = summary["uncertainty"]["comparisons"][k][m]["equal_pass"]
            b = r.get("gap_m")
            if (a is None) != (b is None) or a is not None and abs(a-b)>1.e-8:
                raise ValueError("inconsistent path reduction")
    return list(trial_rows(rows)), json.loads(encoded(summary))


def replay(cfg, out):
    receipt = load(POST/"release.json")
    commitment = receipt["predictions_sha256"]
    entries, job = verify(commitment)
    w = witness(commitment, job)
    report = WITNESS.with_name("review.json")
    first = POST/"first_summary.json"
    if (cfg != config("E007") or receipt["id"] != "E007" or receipt["n"] != 154 or
            digest(first) != receipt["summary_sha256"] or digest(report) != w["review_sha256"]):
        raise ValueError("first score or independent review changed")
    for key, p in [("freeze_sha256", LOCK), ("reference_sha256", POST/"observations.json"),
                   ("claim_sha256", POST/"claim.json"), ("witness_sha256", WITNESS)]:
        if receipt[key] != digest(p):
            raise ValueError("verification mismatch "+key)
    claim = load(POST/"claim.json")
    if (claim["id"] != "E007" or claim["n"] != 154 or claim["plan_sha256"] != digest(LOCK)
            or claim["keys_sha256"] != decoder.KEYS_SHA256 or not re.fullmatch("[0-9a-f]{40}",claim["published"])
            or claim["published"] == w["revision"] or len(roster()) != 154
            or claim["predictions_sha256"] != commitment or claim["witness_sha256"] != digest(WITNESS)):
        raise ValueError("wrong one-time receipt")
    observations = load(POST/"observations.json")
    if observations["origin"] != "ISAS/JAXA" or observations["study"] != "E007":
        raise ValueError("wrong observation product")
    rows, summary = stats(entries, observations["records"])
    identical = sha(encoded(summary)) == receipt["summary_sha256"]
    if not identical:
        close_tree(load(first),summary,atol=1.e-9,rtol=1.e-11)
    files = [LOCK, WITNESS, report, first, *(PUBLISHED.glob("*.json")), *[POST/p for p in
             ("claim.json","release.json","observations.json")]]
    lock = load(LOCK)
    files += [ROOT/p for p in (*lock["prediction"], *lock["scoring"])]
    files = sorted(set(files))
    write_result(cfg, rows, summary, out, files, extra=dict(stage="public-reduction",
                 source="ISAS/JAXA SELENE LALT and NASA LRO LROC NAC",
                 frame="MOON_ME_DE421", reference_radius_m=1737400,
                 first_summary_identical=identical, prediction_sha256=commitment,
                 release_sha256=digest(POST/"release.json")))
    return rows, summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    dst = p.parse_args().output.resolve()
    if not dst.is_relative_to((ROOT/"local/04_训练输出").resolve()) or dst.exists():
        raise ValueError("choose a new working directory under local/04_训练输出")
    results, table = replay(config("E007"), dst)
    print(len(results), "method rows and", table["point"]["evaluated"], "point evaluations")
