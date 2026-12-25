"""Recheck the saved AB01 branch certificates without SciPy or any LP solve."""
from fractions import Fraction
import json
from pathlib import Path

from model import Model, verify
from physical import verify_witness


def replay(archive):
    if not __debug__:
        raise RuntimeError("use assertions")
    for name, item in archive.items():
        report = verify(item["spec"], item["proof"])
        if report != item["report"]:
            raise ValueError("reported score differs from the verified proof")
        m = Model(item["spec"])
        for witness in item["proof"]["witnesses"]:
            verify_witness(m, list(map(Fraction, witness)))
        print(name, report["status"], report["gain_outer"])


if __name__ == "__main__":
    replay(json.loads(Path(__file__).with_name("proofs.json").read_text(encoding="utf-8")))
