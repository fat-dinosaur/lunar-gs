"""E022 public geometry, sealed-receipt contract and memory-only relative references."""
from collections.abc import Mapping
from hashlib import sha256
import json

from eimmart_image import contract as image
from eimmart_score import observations, references, validate_protocol as e020_validate
from eimmart_score.population import ROOT, design, require

PROTOCOL_SHA = "7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f"
SCHEMA = "E022.image-only.1"
TRIAL = "E022"


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf8")


def digest(body):
    return sha256(body).hexdigest()


def validate_protocol(spec=None):
    data = (ROOT/"06_实验与结果/protocols/E022.json").read_bytes()
    require(digest(data) == PROTOCOL_SHA, "E022 protocol drift")
    public = json.loads(data)
    if spec is not None:
        require(type(spec) is dict and encode(spec) == encode(public), "not the frozen protocol")
    require(public["id"] == TRIAL and public["axes"] == ["south", "east"], "trial or axes")
    # Compare all inherited method, direction, coverage and cap fields.
    return e020_validate(dict(public, id="E020"))


def eligibility(rows):
    """Same 3374-key bool dictionary for R063 and the one-shot custodian."""
    validate_protocol()
    _, eligible, _, _ = observations(rows)
    centers = design()[0]
    try:
        job = image.pin(rows[0]["binding"]["job_sha256"])
        for row, site in zip(rows, centers, strict=True):
            b = row["binding"]
            p = b["position"]
            require((p["lon_E"], p["lat_N"]) == (float(site["lon_e"]), float(site["lat_n"])),
                    "wrong horizontal center")
            base = image.binding(p, job)
            base["schema"] = SCHEMA
            require(encode(b) == encode(base),
                    "wrong job, schema or sampling contract")
            image.verify_receipt(row, b)
            require(all(type(record["n"]) is int for record in row["center"].values()),
                    "invalid center counts")
            require(set(row["files"]["pressure.npz"]["arrays"]) ==
                    {"key", "axis_m", "disc_m", "full"}, "wrong pressure array inventory")
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("malformed receipt") from exc
    return eligible


def metadata(rows, eligible):
    # Dict order is the official spots.csv order from observations, not key sort.
    return dict(id=TRIAL, source_trial="E020", engine="aperture_pair",
                protocol_sha256=PROTOCOL_SHA, job_sha256=rows[0]["binding"]["job_sha256"],
                eligible_sha256=digest(encode(list(eligible.items()))),
                eligible_count=sum(eligible.values()), windows=len(rows),
                receipts_sha256=digest(encode([digest(image.encode(r)) for r in rows])))


def normalize(rows, records):
    """Do not infer zero or invent an observation when a key is missing."""
    _, eligible, order, _ = observations(rows)
    unspecified = 0
    if isinstance(records, Mapping):
        require(len(records) == len(order) and set(records) == set(eligible), "wrong reference keys")
        converted = []
        for w, k in order:
            value = records[k]
            if isinstance(value, Mapping):
                if set(value) == {"relative_mm", "reason"}:
                    rec = dict(window=w, local_id=k, **value)
                else:
                    rec = dict(value)
            else:
                # E020 accepts two specific causes for a permitted null. For a
                # bare None use its null branch only, then undo this placeholder
                # in the output histogram. Never assert an unknown cause.
                unspecified += int(value is None and eligible[k])
                reason = "" if value is not None else (
                    "radius_missing" if eligible[k] else "prediction_missing")
                rec = dict(window=w, local_id=k, relative_mm=value, reason=reason)
            converted.append(rec)
        records = converted
    require(type(records) is list and len(records) == 3374 and
            all(type(r) is dict and type(r.get("reason")) is str for r in records),
            "expected complete reference records")
    records = [dict(r) for r in records]
    refs, reasons = references(order, eligible, records)
    if unspecified:
        reasons["radius_missing"] -= unspecified
        if not reasons["radius_missing"]:
            del reasons["radius_missing"]
        reasons["unspecified_missing"] = unspecified
    return records, refs, reasons
