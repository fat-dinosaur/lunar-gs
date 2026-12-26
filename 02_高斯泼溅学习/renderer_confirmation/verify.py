"""Read-only integrity gate. No labels, truth, secret key or fitting code needed."""
import argparse
import json
from pathlib import Path

from common import load_index, locked, require, separate
from bundle import inspect


def verify(phase, inbox, pred, input_release, expected_root=None):
    separate(inbox, pred)
    index = load_index(inbox, phase, input_release)
    report = inspect(index, inbox, pred)
    require(report["freeze"] == locked(), "sources changed during verification")
    if expected_root is not None:
        require(report["prediction_root"] == expected_root, "unaccepted predictions")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("development", "formal"))
    ap.add_argument("--inbox", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--input-release", required=True)
    ap.add_argument("--expected-root")
    print(json.dumps(verify(**vars(ap.parse_args())), indent=2))
