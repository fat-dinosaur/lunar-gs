"""Public E014 custody ledger and optional private integrity check. No network or field decoders."""
import argparse
from dataclasses import dataclass
import json

from archive import (CACHE, CAP, FROZEN, HERE, INPUTS, LOG, Job, csv_bytes, digest,
                     read_events, registry, replay, verify)
from custody import need
from nomination import table

PRECOMMIT = "c52593f1b27990eb500015ca565a515890bf389f"
PLAN_DIGEST = "b255652c4a20c697992f5d0d8b03d410bedb8e2d40f1283df25a8dea3bd65429"


def text_bytes(name):
    return (HERE/name).read_bytes().replace(b"\r\n", b"\n")


@dataclass(frozen=True)
class Record:
    job: Job
    sha256: str

    def check_local(self):
        """Optional custodian-only check. The return value is a digest."""
        return verify(self.job, self.sha256)


def assemble(jobs, events):
    accepted, tries, charged, _, pending = replay(jobs, events)
    need(pending is None and not tries and len(accepted) == len(jobs), "incomplete archive")
    index = []
    for j, event in zip(jobs, accepted, strict=True):
        a, b = j.span.byte_range
        index.append(dict(window=j.window, file=j.filename, orbit=j.span.orbit, product=j.span.product,
                          first_record=j.span.first, last_record=j.span.last, byte_start=a, byte_end=b,
                          nbytes=j.size, sha256=event["sha256"]))
    attempts = []
    for i in range(0, len(events), 2):
        x, y = events[i:i+2]
        gap = int((x["start"] - events[i-1]["end"])*1000) if i else None
        attempts.append(dict(attempt=x["attempt"], window=x["window"], min_gap_ms=gap,
                             status=y["status"], charge=x["charge"] - int("sha256" in y),
                             failure=y.get("failure", "")))
    need(charged == sum(x["charge"] for x in attempts), "charge reconciliation")
    return index, attempts


def verify_public(jobs, index, attempts):
    """Cross-check the index against the independent prior plan and ordered transfer summary."""
    need(len(index) == len(jobs) == 436 and len(attempts) >= len(index), "archive cardinality")
    records = {}
    charged, retries, gaps = 0, 0, []
    for i, row in enumerate(attempts):
        need(len(records) < len(jobs), "extra attempt")
        job = jobs[len(records)]
        need(int(row["attempt"]) == i+1 and row["window"] == job.window, "attempt order")
        if i:
            need(int(row["min_gap_ms"]) >= 1500, "archive pacing")
            gaps.append(int(row["min_gap_ms"]))
        else:
            need(row["min_gap_ms"] in (None, ""), "first request")
        charge = int(row["charge"])
        charged += charge
        need(charged <= CAP, "total body cap")
        if row["failure"]:
            retries += 1
            need(retries <= 2 and charge == job.size + 1, "failed attempt accounting")
            continue
        need(int(row["status"]) == 206 and charge == job.size, "successful attempt")
        retries = 0
        entry = index[len(records)]
        expected = job.manifest()
        for key in ("window", "file", "orbit", "product", "first_record", "last_record",
                    "byte_start", "byte_end", "nbytes"):
            need(str(entry[key]) == str(expected[key]), "index / plan " + key)
        token = entry["sha256"]
        need(len(token) == 64 and all(c in "0123456789abcdef" for c in token), "malformed SHA")
        need(job.window not in records, "duplicate receipt")
        records[job.window] = Record(job, token)
    need(len(records) == 436 and sum(r.job.size for r in records.values()) == 259840,
         "missing original")
    return records, dict(requests=len(attempts), successes=len(records), failures=len(attempts)-len(records),
                         charged_body_bytes=charged, inclusive_cap_bytes=CAP, min_gap_ms=min(gaps))


def summary(records, transport, index_raw, attempts_raw):
    return dict(trial="E014", stage="opaque_custody", site="JACKSONPK01", side="RR",
                nomination_commit=FROZEN, archive_plan_commit=PRECOMMIT, archive_plan_sha256_lf=PLAN_DIGEST,
                frozen_inputs_sha256_lf=INPUTS, transport=transport, windows=len(records),
                frames=sum(r.job.span.count for r in records.values()), record_bytes=256,
                archive_bytes=sum(r.job.size for r in records.values()),
                strong_etag_checked=True, last_modified_checked=True, range_total_checked=True,
                decoded_fields_in_this_stage=[], evaluation_authorized=False,
                output_sha256_lf={"archive.csv":digest(index_raw),"archive_requests.csv":digest(attempts_raw)})


def public_index():
    """Public entry point. No local archive access. Returns an immutable record per window ID."""
    need(digest(text_bytes("archive_plan.csv")) == PLAN_DIGEST, "changed archive plan")
    raw_index = text_bytes("archive.csv")
    raw_requests = text_bytes("archive_requests.csv")
    records, transport = verify_public(registry(), table(raw_index), table(raw_requests))
    expected = summary(records, transport, raw_index, raw_requests)
    need(json.loads(text_bytes("archive.json")) == expected, "changed ledger")
    return records


def rebuild(create=False):
    """Private custodian-only pass over the exact 436 original byte strings."""
    jobs = registry()
    need(digest(text_bytes("archive_plan.csv")) == PLAN_DIGEST, "changed plan")
    index, attempts = assemble(jobs, read_events())
    records, transport = verify_public(jobs, index, attempts)
    need({x.name for x in CACHE.iterdir()} == {LOG.name, *(job.filename for job in jobs)},
         "private custody inventory")
    for r in records.values():
        r.check_local()
    index_raw = csv_bytes(index)
    requests_raw = csv_bytes(attempts)
    report = summary(records, transport, index_raw, requests_raw)
    data = {"archive.csv":index_raw, "archive_requests.csv":requests_raw,
            "archive.json":(json.dumps(report, indent=2)+"\n").encode("ascii")}
    for name, body in data.items():
        if create:
            with (HERE/name).open("xb") as f:
                f.write(body)
        else:
            need(text_bytes(name) == body, name)
        print(name, digest(body))
    need(records == public_index(), "public / private disagreement")
    print(transport)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--verify-local", action="store_true")
    args = parser.parse_args()
    if args.create or args.verify_local:
        rebuild(args.create)
    else:
        print("verified public windows", len(public_index()))
