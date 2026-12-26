"""Recheck the saved main AB02 certificate using only rational arithmetic."""
import json
from pathlib import Path

from certificate import decide, verify


DIRECTIONS = ((("-1/2", "1/2"), "symmetric"), ((0, "1/2"), "short"), ((0, "8/5"), "long"))


def scores(report):
    return {name: decide(report, a, b) for (a, b), name in DIRECTIONS}


if __name__ == "__main__":
    packet = json.loads(Path(__file__).with_name("proof.json").read_text(encoding="utf-8"))
    report = verify(**packet)
    print(report)
    print(scores(report))
