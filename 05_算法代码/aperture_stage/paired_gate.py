"""Owner-only E022 paired synthetic gate. No image or scoring imports."""
import hashlib
import json
import re

SCHEMA = "E022.paired.synthetic.1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "wrong evidence digest")
    return value


def integer(value, lo, hi):
    require(type(value) is int and lo <= value <= hi, "wrong count")
    return value


def arm_digest(value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    return hashlib.sha256(raw).hexdigest()


def tally(row, n):
    integer(row.get("n"), n, n)
    integer(row.get("dangerous"), 0, 0)
    rejected = integer(row.get("rejected"), 0, n)
    six = integer(row.get("qualified"), 0, n-rejected)
    ten = integer(row.get("qualified10"), 0, six)
    integer(row.get("extension_losses"), six-ten, six-ten)
    digest(row.get("prediction_sha256"))
    digest(row.get("summary_sha256"))


def verify_arm(row, arm, engine):
    require(row["arm"] == arm and row["engine"] == engine and row["schema"] == SCHEMA
            and row["split"] == "test" and set(row["groups"]) == {"a", "b"}, "wrong arm")
    tally(row, 10)
    require(arm_digest({k: v for k, v in row.items() if k != "summary_sha256"}) == row["summary_sha256"],
            "changed arm summary")
    for group in row["groups"].values():
        tally(group, 5)
    for name in ("qualified", "qualified10", "extension_losses", "dangerous", "rejected"):
        require(sum(g[name] for g in row["groups"].values()) == row[name], "inconsistent group sum")


def verify(report, prediction_sha256):
    require(report.get("schema") == SCHEMA and report.get("split") == "test"
            and digest(report.get("prediction_sha256")) == digest(prediction_sha256),
            "wrong E022 test or joint seal")
    integer(report.get("n"), 10, 10)
    integer(report.get("dangerous"), 0, 0)
    six = integer(report.get("qualified"), 9, 10)
    ten = integer(report.get("qualified10"), 0, six)
    integer(report.get("extension_losses"), six-ten, six-ten)
    require(report.get("diagnostic") is False and report.get("primary") == "common6"
            and report.get("paired_pass") is True and report.get("proceed") is True,
            "E022 six-method admission failed")
    require(set(report["artifacts"]) == {"pairs", "matched"}, "missing paired table commitment")
    for value in report["artifacts"].values():
        digest(value)
    identity = report["identities"]
    for name in ("both_chosen", "chosen_equal", "status_equal"):
        integer(identity.get(name), 10, 10)
    # The sparse result is a diagnostic, never an extra release criterion.
    integer(identity.get("sparse_equal"), 0, 10)
    arms = report["arms"]
    require(set(arms) == {"old", "new"}, "both arms required")
    verify_arm(arms["old"], "old", "eimmart_pair")
    verify_arm(arms["new"], "new", "aperture_pair")
    for key in ("a", "b"):
        require(arms["old"]["groups"][key]["rejected"] == arms["new"]["groups"][key]["rejected"],
                "inconsistent status totals")
    require(set(report["domains"]) == {"common6", "common"}, "missing area domain")
    eligible = {}
    for key, field, paired_field in (("common6", "qualified", "paired_pass"),
                                     ("common", "qualified10", "paired_pass10")):
        domain = report["domains"][key]
        strict = integer(domain.get("strict"), 0, 10)
        decrease = integer(domain.get("decreased"), 0, 10-strict)
        integer(domain.get("equal"), 10-strict-decrease, 10-strict-decrease)
        total = integer(domain.get("new_total"), 0, 10)
        require(set(domain["new_by_group"]) == {"a", "b"}
                and total == report[field] == arms["new"][field], "wrong domain total")
        for group, value in domain["new_by_group"].items():
            require(integer(value, 0, 5) == arms["new"]["groups"][group][field], "wrong group count")
        paired = strict >= 9 and decrease == 0
        quota = min(domain["new_by_group"].values()) >= 4 and total >= 9
        require(domain["paired_pass"] is paired and domain["quota_pass"] is quota
                and report[paired_field] is paired, "wrong domain verdict")
        eligible[key] = paired and quota
    require(eligible["common6"] and report["extension_pass"] is eligible["common"],
            "wrong E022 eligibility")
    return eligible
