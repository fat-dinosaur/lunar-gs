"""Run standard-library checks on a minimal disposable copy of the public release."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE.parent.relative_to(ROOT)
SEAL = DATA / "lunokhod_sim_seal"
RELEASE = DATA / "lunokhod_sim_release"


def run(root):
    return subprocess.run([sys.executable, "-I", "-B", str(RELEASE / "verify.py"), "--decode"],
                          cwd=root, capture_output=True)


def exercise(root):
    sources = json.loads((ROOT / SEAL / "sources.json").read_bytes())
    files = [Path(f["path"]) for f in sources["files"]]
    files.extend(SEAL / name for name in ("manifest.json", "sources.json"))
    files.extend(RELEASE / name for name in ("cases.json", "seed.hex", "quality.json", "release.json", "verify.py"))
    for f in files:
        (root / f).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / f, root / f)
    result = run(root)
    result.check_returncode()
    seed = (root / "local/lunokhod_sim/public.seed").read_bytes()
    manifest = json.loads((ROOT / SEAL / "manifest.json").read_bytes())
    if sha256(seed).hexdigest() != manifest["prior_seed_sha256"]:
        raise RuntimeError("seed recovery failed")
    print("Minimal public package and binary seed verified")
    # Refresh only the later file checksum, forcing verification against earlier commitments.
    for name, error in (("seed.hex", b"master seed"), ("cases.json", b"cases.json"),
                        ("quality.json", b"truth_sha256")):
        path = root / RELEASE / name
        if name == "seed.hex":
            content = b"01"*32 + b"\n"
        else:
            records = json.loads(path.read_bytes())
            if name == "cases.json":
                records.reverse()
            else:
                records[0]["truth_sha256"] = records[1]["truth_sha256"]
            content = json.dumps(records).encode()
        path.write_bytes(content)
        ref = root / RELEASE / "release.json"
        updated = json.loads(ref.read_bytes())
        updated["sha256_lf"][name] = sha256(content).hexdigest()
        ref.write_bytes(json.dumps(updated).encode())
        bad = run(root)
        if not bad.returncode or b"ValueError: " not in bad.stderr or error not in bad.stderr.splitlines()[-1]:
            raise RuntimeError(f"unexpected result for {name}", bad.stderr)
        shutil.copyfile(HERE / name, path)
        shutil.copyfile(HERE / "release.json", ref)
    print("Rejected substituted seed, reversed parameters and wrong truth identity")


if __name__ == "__main__":
    local = ROOT / "local/lunokhod_sim"
    local.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local) as tmp:
        exercise(Path(tmp))
