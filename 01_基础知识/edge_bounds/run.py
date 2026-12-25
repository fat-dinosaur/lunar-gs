"""Reproduce EB01 geometry and artificial examples; no formal samples or labels."""
import argparse
import hashlib
import json
from pathlib import Path

import bounds
import checks
import geometry


ROOT = Path(__file__).resolve().parent


def compute():
    files = ("protocol.md", "bounds.py", "geometry.py", "checks.py", "run.py")
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for name in files}
    return dict(scope="EB01 synthetic only", sha256_lf=hashes, geometry=geometry.verify(bounds),
                enumeration=checks.enumeration(), constants=checks.constants(),
                triangles=checks.triangles(), contamination=checks.contamination(),
                mixed=checks.mixed(), extremes=checks.extremes())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    result = compute()
    data = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    f = ROOT/"evidence.json"
    if args.save:
        f.write_text(data, encoding="utf-8", newline="\n")
    print("checks passed; computed sha256", hashlib.sha256(data.encode()).hexdigest())
    print("same JSON", f.exists() and f.read_text(encoding="utf-8") == data)
    print("bounds.py LF sha256", result["sha256_lf"]["bounds.py"])
    print("geometry", result["geometry"])
    print("local tests", result["enumeration"])
    print("worst-case examples", result["contamination"])
