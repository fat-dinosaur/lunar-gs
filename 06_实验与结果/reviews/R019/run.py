"""Independent synthetic self-check only. No experiment result or roster arguments."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import fixtures
import inference
import probes
import snapshot

ROOT = Path(__file__).resolve().parent
FILES = ("PLAN.md", "accept_public.py", "fixtures.py", "inference.py", "probes.py", "snapshot.py", "run.py")


def main():
    if not __debug__:
        raise ValueError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--terrain", required=True, type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data, pinned = snapshot.check(args.terrain)
    report = dict(scope="source review and synthetic validation only; no formal scores", snapshot=pinned)
    report["reviewer_lf_sha256"] = {
        f: sha256((ROOT/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in FILES
    }
    report["generator_bounds"] = probes.domain()
    report["analytic"] = probes.tests()
    report["frozen_camera"] = snapshot.frozen_probe(data)
    report["synthetic_order"] = snapshot.order_probe(data)
    print("source pins, geometry and short synthetic controls OK", flush=True)
    report["inference"] = inference.selftest()
    report["gate_cases"] = fixtures.gate_checks()
    print("all 41 success counts and boundary cases OK", flush=True)
    report["synthetic_exports"] = fixtures.selftest()
    payload = json.dumps(report, indent=2, allow_nan=False)+"\n"
    target = ROOT/"evidence.json"
    if args.save:
        target.write_text(payload, encoding="utf-8", newline="\n")
    else:
        if json.loads(target.read_text(encoding="utf-8")) != json.loads(payload):
            raise ArithmeticError("review evidence changed")
    print("R019", "saved" if args.save else "verified", "synthetic data only")


if __name__ == "__main__":
    main()
