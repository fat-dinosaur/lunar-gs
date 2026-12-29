"""POLAR dual illumination. Public file conventions and source signatures."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "06_实验与结果/records/E046"
BASE = RECORD.with_name("E042")
METHODS = "LRPSFJH"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def store(path, value):
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(value, out, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        out.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Signature mismatch {path}")


def inputs(run, station):
    source = load(BASE / "predictions.json")["views"]
    paths = []
    for lamp in ("30", "270"):
        view = f"{station}_{lamp}"
        for stem in ("input", "prediction"):
            path = run / (stem + "s") / (view + ".npz")
            verify(path, source[view][stem + "_sha256"])
            paths.append(path)
    return paths
