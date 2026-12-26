"""Input, manifest and freeze utilities. No scene parameters or target access."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
SOURCES = ("plan.md", "__init__.py", "adaptive.py", "protocol.py", "synth.py",
           "predict.py", "evaluate.py", "test_gate.py", "summary.py",
           "../relief_update/__init__.py", "../relief_update/relief_update.py",
           "../relief_inverse/__init__.py", "../relief_inverse/relief_inverse.py")
NAMES = ("images", "init", "slopes")


def check(ok, what):
    if not ok:
        raise RuntimeError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def array_sha(arr):
    head = str((arr.shape, arr.dtype.str)).encode("ascii")
    return sha(head+np.ascontiguousarray(arr).tobytes())


def hashes(values):
    return {k: array_sha(v) for k, v in values.items()}


def save_table(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), file=f)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def committed(path):
    check(Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() == ROOT,
          "run from the owning worktree")
    name = path.resolve().relative_to(ROOT).as_posix()
    check(git("show", "HEAD:"+name) == path.read_bytes(), "commit required for "+name)
    return git("log", "-1", "--format=%H", "--", name).decode().strip()


def sources():
    return {p: digest(HERE/p) for p in SOURCES}


def verify(split):
    check(split in ("dev", "blind"), "unknown split")
    if split == "blind":
        committed(HERE/"lock.json")
        check(read_json(HERE/"lock.json") == sources(), "source freeze")
    return HERE/"outputs"/split


if __name__ == "__main__":
    if sys.argv[1:] != ["seal"]:
        raise SystemExit("use seal after development")
    check((HERE/"dev_scores.csv").is_file() and not (HERE/"outputs"/"blind").exists(),
          "seal order")
    save_json(HERE/"lock.json", sources())
