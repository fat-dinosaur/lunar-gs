"""冻结和门禁字段的纯字节核验。没有从汇总路径读取文件的接口。"""
import json
from pathlib import PurePosixPath

from identity import GATE_DIGESTS, check, check_job, decode, encode, pin, sha

GATE_SCHEMA = "E014.JACKSONPK01.double-right.synthetic.1"
TABLES = {"cases", "methods", "edges", "sectors", "bearings"}
FIELDS = {"schema", "split", "primary", "n", "qualified", "qualified10", "dangerous", "proceed",
          "extension_pass", "extension_losses", "prediction_sha256", "artifacts"}


def check_label(label):
    p = PurePosixPath(label)
    parts = p.parts
    check(p.as_posix() == label and not p.is_absolute() and ".." not in parts
          and "\\" not in label and ":" not in label and not any(s.endswith((" ", ".")) for s in parts)
          and p.name == "summary.json" and
          ((len(parts) >= 4 and parts[:2] == ("06_实验与结果", "replication")) or
           (len(parts) >= 3 and parts[0] == "local" and parts[1].casefold() != "worktrees"))
          and any(part.lower().startswith("e014") for part in parts[1:-1]), "summary label")


def summary(raw, gate):
    check(len(raw) <= 100_000 and sha(raw) == pin(gate["summary_sha256"]), "gate summary bytes")
    row = decode(raw)
    check(set(row) == FIELDS and row["schema"] == GATE_SCHEMA and
          row["split"] == "test" and row["primary"] == "common6" and
          row["prediction_sha256"] == pin(gate["prediction_sha256"]), "summary identity")
    check(all(type(row[k]) is int for k in ("n", "qualified", "qualified10", "dangerous",
                                             "extension_losses")), "summary integers")
    check(row["n"] == 5 and row["qualified"] in (4, 5) and row["dangerous"] == 0
          and row["proceed"] is True, "six-method gate")
    ten = row["qualified10"]
    check(0 <= ten <= row["qualified"] and row["qualified"]-ten == row["extension_losses"]
          and row["extension_pass"] is (ten >= 4), "extension consistency")
    check(isinstance(row["artifacts"], dict) and set(row["artifacts"]) == TABLES, "artifact names")
    for h in row["artifacts"].values():
        pin(h)
    return dict(qualified=row["qualified"], qualified10=ten, extension_pass=row["extension_pass"])


def bind(lock_raw, summary_raw, job, job_sha256):
    """No real data input in preflight. Later use requires separate material and authority."""
    audit = check_job(job, job_sha256)
    check(len(lock_raw) <= 8_000_000 and sha(lock_raw) == job["freeze_sha256"], "freeze bytes")

    def unique(pairs):
        values = dict(pairs)
        check(len(values) == len(pairs), "duplicate freeze key")
        return values

    lock = json.loads(lock_raw.decode("utf8"), object_pairs_hook=unique)
    encode(lock)  # Reject nonfinite values. The lock itself is pinned by raw bytes.
    required = {"id", "prediction", "assets_sha256", "gate"}
    check(set(lock) in (required, required | {"scoring"}) and lock["id"] == "E014"
          and lock["prediction"] == job["prediction"] and lock["assets_sha256"] == audit["assets_sha256"],
          "freeze identity")
    gate = lock["gate"]
    check(set(gate) == GATE_DIGESTS | {"summary"} and
          {k: gate[k] for k in GATE_DIGESTS} == job["gate"], "freeze gate fields")
    check_label(gate["summary"])
    return summary(summary_raw, gate)
