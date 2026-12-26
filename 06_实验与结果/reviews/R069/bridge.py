"""R069 cross-check for already reviewed IN-MEMORY inputs. Never opens, grants or claims."""
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json

import contract as image
import paired_gate as stage
from aperture_delivery import gate

BANDS = (23.59, 23.80, 24.01, 24.22, 24.43, 24.64)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def compact(obj):
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False,
                     sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def band(latitude):
    check(type(latitude) in (float, int) and BANDS[0] <= latitude < BANDS[-1], "latitude")
    return bisect_right(BANDS, latitude)


def eligibility(keys, mask):
    check(len(keys) == len(set(keys)) == 3374 and set(keys) == mask.keys()
          and all(type(mask[k]) is bool for k in keys), "fixed_point")
    return compact([[k, mask[k]] for k in keys])


def reconcile(report, job, registration, target, *, reviewed, pool):
    """Independent owner commitments are required. No inference of trust from a self-supplied hash.

    reviewed contains independent SHA-256 pins for the job, full freeze, gate evidence,
    reviewed ordered cases, sealed prediction, review contract, engine files, preflight,
    material and fixed-point mask, plus the scope and number of eligible keys.
    pool is the independently frozen window -> latitude mapping of the 118 candidates.
    """
    image.verify_job(job)
    check(image.sha(image.encode(job)) == reviewed["job_sha256"], "job")
    check(image.sha(image.encode(report)) == job["gate"]["summary_sha256"], "summary")
    domains = stage.verify(report, job["gate"]["prediction_sha256"])
    check(domains == job["eligibility"], "job_domains")
    check(len(pool) == 118 and {int(k.split("-")[0]) for k in pool} == gate.POOL
          and Counter(map(band, pool.values())) == dict(enumerate((14, 24, 22, 27, 31), 1)), "pool")
    cases = registration["cases"]
    result = gate.paired(cases, set(pool))
    check(domains == dict(common6=result["six_passed"], common=result["ten_passed"]), "domain_mismatch")
    check(all(band(pool[r["window"]]) == r["band"] for r in cases), "band_mismatch")
    for i, domain in enumerate(("common6", "common")):
        d = report["domains"][domain]
        check((d["strict"], d["decreased"]) ==
              (result["strict_increases"][i], result["decreases"][i]), "area_mismatch")
    for arm in ("old", "new"):
        for group in "ab":
            rows = [r[arm] for r in cases if r["group"] == group]
            g = report["arms"][arm]["groups"][group]
            check(sum(x["status"] != "ok" for x in rows) == g["rejected"]
                  and tuple(map(sum, zip(*(gate.arm(x) for x in rows), strict=True))) ==
                  (g["qualified"], g["qualified10"]), "counts")
    check(reviewed["paired_sha256"] == result["paired_sha256"] == compact(cases), "other_cases")
    body = dict(trial="E022", source_trial="E020", engine="aperture_pair", protocol_commit=gate.PROTOCOL,
                admission=result, scope=reviewed["scope"], eligible_count=reviewed["eligible_count"])
    check(body["scope"] == "six" or (body["scope"] == "ten" and domains["common"]), "scope")
    for k in ("freeze_sha256", "gate_sha256", "prediction_sha256", "review_contract_sha256",
              "engine_files_sha256", "packet_set_sha256", "preflight_sha256", "eligible_sha256"):
        body[k] = image.pin(reviewed[k])
    check(registration.keys() == {"trial", "engine", "scope", "cases", "freeze_sha256",
          "gate_sha256", "prediction_sha256", "review_contract_sha256"}
          and all(registration[k] == body[k] for k in registration if k != "cases"), "registration")
    check(compact(target) == compact(dict(**body, target_sha256=compact(body))), "target")
    return domains
