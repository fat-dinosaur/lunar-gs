"""Stage 1. Reproduce R013 on trials alone. Does not open the author's summary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# Confined to this CPU process and any numerical libraries it loads.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"R013"
CLI_REPORT = HERE/"independent.json"
CSV_SHA = "a49b464cb25f561a78740440bbb0b96d943a1639bc703cbb20712f13876b48f3"
R013 = {"audit.py": "812ce51a3f49f75069bb505429125e3c6acba8dcb9182d93e1ea65e53a47cbf0",
        "inference.py": "8ed97db75a208f519060302153c9e5bbd66f90317038427c8bccd749caf62dc3"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


for filename, expected in R013.items():
    check(digest((OLD/filename).read_bytes()) == expected, "unexpected R013 version")
sys.path.insert(0, str(OLD))
import audit
import inference
sys.path.pop(0)
check(Path(audit.__file__).resolve() == OLD/"audit.py" and
      Path(inference.__file__).resolve() == OLD/"inference.py", "unexpected review module")


def encode(report):
    return (json.dumps(report, allow_nan=False, sort_keys=True, indent=2)+"\n").encode("utf8")


def independent(path):
    raw = path.read_bytes()
    check(digest(raw) == CSV_SHA, "wrong E006 trials")
    return audit.rebuild(raw, "evaluation")


def stage1():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trials", type=Path, required=True)
    cli.add_argument("--save", action="store_true", help="create local independent.json once")
    args = cli.parse_args()
    report = independent(args.trials)
    encoded = encode(report)
    if args.save:
        with CLI_REPORT.open("xb") as out:
            out.write(encoded)
    print("R013 SHA256", digest(encoded))
    print("trials SHA256", report["csv_sha256"])
    print("needs_precision", report["needs_precision"], "near_one", report["near_one_m"])
    print("rows", report["summary"]["n_rows"], "passed_all", report["summary"]["passed_all"])
    for label, c in report["summary"]["comparisons"].items():
        print(label, {k: v for k, v in c.items() if k not in ("components", "incomplete")})
        print("bounds", report["bounds"][label])
    for m, row in report["summary"]["methods"].items():
        print(m, row["complete"], row["over_1m"], row["R"])


if __name__ == "__main__":
    stage1()
