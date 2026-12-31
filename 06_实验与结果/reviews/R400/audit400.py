"""Replay committed main-arm evidence with the independent checker and stdlib."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from recheck import verify

HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def panel(flag):
    return json.loads(subprocess.check_output([sys.executable, "-B", str(HERE/"panel.py"), flag],
                                             env=dict(os.environ, PYTHONIOENCODING="utf-8")))


def seal(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    seal_record = json.loads((HERE/"sealed.json").read_bytes())
    certificates = json.loads((HERE/"proofs.json").read_bytes())
    data = panel("--blind")
    require(seal(data) == seal_record["input"], "changed observations")
    checked, guards, truth, passed, missed = 0, 0, 0, 0, 0
    for c, row, item, key in zip(data, seal_record["rows"], certificates, panel("--key"), strict=True):
        require(c["id"] == item["id"] == row["id"] == key["id"] and seal(c) == row["case"], "id")
        report = item["report"]
        original = row["arms"]["joint"]
        require(report["mode"] == "joint" and len(report["members"]) == 1+len(c["options"]), "menu")
        for j, (group, expected) in enumerate(zip(report["members"], original["states"], strict=True)):
            require(len(group) == 1 and group[0]["status"] == expected, "membership")
            box = [[0., 1.]]*(len(c["old"])+int(j != 0))
            verify(c, j-1, box, False, group[0])
            checked += expected != "unknown"
            guards += len(group[0].get("cover", []))
            if key["valid"] and j == key["truth"]+1:
                verify(c, j-1, box, False, dict(status="feasible", a=key["alpha"], x=key["colors"]))
                require(expected != "excluded", "excluded attainable truth")
                truth += 1
        states = original["states"]
        if original["index"] is not None:
            h = original["index"]+1
            require(states[h] == "feasible", "missing object")
            if h:
                require(all(v == "excluded" for i, v in enumerate(states) if i != h), "not forced")
            passed += 1
        else:
            require(states.count("feasible") > 1 or "unknown" in states or set(states) == {"excluded"},
                    "unjustified abstention")
            missed += 1
        require(report["index"] == original["index"] and report["label"] == original["label"],
                "different commit")
    print("main evidence", checked, "separating intervals", guards, "in-model generating actions", truth,
          "writable", passed, "abstained", missed)


if __name__ == "__main__":
    main()
