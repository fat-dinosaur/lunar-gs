"""E013 no-go receipt only. Does not connect to any endpoint or inspect raw storage."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITES = HERE.parent / "reiner_sites"


def require(condition):
    if not condition:
        raise ValueError("invalid no-go receipt, keep acquisition blocked")


def check():
    status = json.loads((HERE/"status.json").read_text("utf8"))
    names = {"summary.json", "certificate.csv", "candidates.csv", "plan.md", "lock.json"}
    require(set(status["geometry_sha256_lf"]) == names)
    for name in names:
        raw = (SITES/name).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == status["geometry_sha256_lf"][name])
    decision = json.loads((SITES/"summary.json").read_text("utf8"))
    require(status["trial"] == decision["trial"] == "E013")
    require(decision["decision"] == "infeasible" and decision["authorized_for_rdr"] is False)
    require(all(decision[k] == 0 for k in ("centers","frames","spots","edges")))
    proof = decision["certificate"]
    require(proof["orbits"] == [6677,9805] and proof["packing_maximum_without_quotas_or_strata"]
            == 23 < proof["required_minimum"] == 24)
    require(status["decision"] == "blocked_geometry_infeasible")
    require(status["authorized_for_rdr"] is False and status["score_authorized"] is False)
    require(status["authorized_windows"] == [] and status["archive_status"] == "not_acquired")
    require(all(status[k] == 0 for k in ("http_requests","raw_records","raw_bytes")))


if __name__ == "__main__":
    check()
    print("Confirmed E013 STOP: no authorized windows, no acquisition.")
