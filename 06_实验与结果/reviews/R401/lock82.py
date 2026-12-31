"""Source pins cover the transferred implementations and CPU camera dependencies."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = ROOT/"05_算法代码/ellipsoid_gs"
LOCK = HERE/"lock.json"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def document():
    pins = [HERE/name for name in ("PLAN.md", "FIRST.md", "SOURCES.md", "audit82.py",
                                   "work82.py", "run.py", "verify.py", "synthetic.py",
                                   "lock82.py", "SYNTHETIC.json", "LOCK.md")]
    pins += [CODE/name for name in ("native82_field.py", "native82_dense.py", "native82_group.py",
                                    "native82_read.py", "field.py", "stereo78.py")]
    pins += [CODE.parent/"stereo_gs/render41.py", HERE.parent/"R387/evidence.py",
             HERE.parent/"R384/support.json"]
    return dict(baseline="02d6f5ee053fb408a0b08e8184e39c8e7e5115f1",
                lf_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in pins})


def require_lock():
    if document() != json.loads(LOCK.read_text(encoding="utf8")):
        raise ValueError("source freeze")
    return digest(LOCK)


if __name__ == "__main__":
    with LOCK.open("x", encoding="utf8", newline="\n") as f:
        json.dump(document(), f, sort_keys=True, ensure_ascii=False, indent=1)
        f.write("\n")
    print(require_lock())
