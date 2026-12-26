"""E019 owner only. Reuse the E016 camera and batch format with a fresh master."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import secrets
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "01_基础知识"
DATA = ROOT / "04_月球数据"
ALG = ROOT / "05_算法代码"
sys.path[:0] = list(map(str, (HERE, BASE, DATA, ALG)))

from predict19 import LIMIT, job_bytes, ledger, put, source
from paired_batch import generate_batch, verify_batch, verify_inputs
from paired_batch.public import directory, encode, read, require, sha

PLAN = ROOT / "06_实验与结果/protocols/E019_实施.md"
FREEZE = HERE / "freeze.json"
RUNTIME = ROOT / "local/external/E019"
STEPS = ("commitment.json", "input.json", "prediction.json")
DEV = bytes(range(32))


def predict_files():
    files = {"code/predict19.py": HERE / "predict19.py"}
    for folder, pkg, modules in (
        (BASE, "shape_continuum", "__init__ kernel"),
        (BASE, "shape_evidence", "__init__ support outer"),
        (DATA, "paired_batch", "__init__ public"),
        (ALG, "guarded_gs", "inverse"),
        (ALG, "certified_patch", "__init__ scan"),
    ):
        for module in modules.split():
            path = folder / pkg / (module + ".py")
            files["code/" + path.relative_to(ROOT).as_posix()] = path
    return files


def sources(dev=False):
    paths = [*predict_files().values(), HERE / "custodian19.py", HERE / "score19.py",
             HERE / "test19.py", HERE / "README.md", DATA / "paired_batch/custody.py",
             DATA / "paired_relief/__init__.py", DATA / "paired_relief/sensor.py",
             DATA / "paired_relief/PLAN.md", BASE / "shape_continuum/EXTRA.md",
             ALG / "guarded_relief/plan.md",
             ALG / "guarded_relief/tie.md"]
    paths.extend(ALG / "guarded_relief" / name for name in ("__init__.py", "operators.py", "check.py"))
    paths.extend(BASE / pkg / name for pkg in ("shape_continuum", "shape_evidence")
                 for name in ("audit.py", "PLAN.md", "proof.md"))
    out = {p.relative_to(ROOT).as_posix(): sha(read(p, 1024 * 1024)) for p in paths}
    if not dev:
        require(read(PLAN, 1024 * 1024).strip(), "missing E019 plan")
        out[PLAN.relative_to(ROOT).as_posix()] = sha(read(PLAN, 1024 * 1024))
    return out


def lock(dev=False):
    software = dict(python=platform.python_version(), os=platform.system(),
                    numpy=version("numpy"), scipy=version("scipy"))
    return encode(dict(id="E019", inputs=sources(dev), software=software, dev=dev,
                       protocol="development-only" if dev else PLAN.relative_to(ROOT).as_posix(),
                       groups=4 if dev else 64, scenes_per_group=8))


def published(rev, n):
    """Formal owner only, check that each preceding stage is on public main."""
    require(n in range(4) and re.fullmatch("[a-f0-9]{40}", rev), "published milestone")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects", *args])

    require(read(FREEZE, LIMIT) == lock(), "not frozen")
    result = git("ls-remote", "origin", "refs/heads/main").decode().split()
    require(len(result) == 2 and result[1] == "refs/heads/main", "origin main")
    git("merge-base", "--is-ancestor", rev, result[0])
    for p in (FREEZE, *[HERE / k for k in STEPS[:n]]):
        require(git("show", rev + ":" + p.relative_to(ROOT).as_posix()) == read(p, LIMIT),
                "unpublished milestone")
    for key, digest in sources().items():
        require(sha(git("show", rev + ":" + key)) == digest, "published sources differ")


def stage(work, image_pin, dev, freeze):
    verify_inputs(work / "images", image_pin, dev=dev)
    files = predict_files()
    for name, path in files.items():
        put(work / name, read(path, 1024 * 1024))
    code = source(work)
    require(code == {k: sha(read(p, 1024 * 1024)) for k, p in files.items()}, "staging error")
    raw = job_bytes(dev, image_pin, code, freeze)
    put(work / "job.json", raw)
    return sha(raw)


def descriptor(private, images, job, dev, freeze):
    return dict(id="E019", dev=dev, private=private, images=images, job=job,
                freeze_sha256=freeze, groups=4 if dev else 64, scenes=32 if dev else 512)


def generate(master, folder, dev, *, approved=False):
    private, work = folder / "vault", folder / "work"
    freeze = sha(lock(dev))
    if not dev:
        require(approved is True and read(FREEZE, LIMIT) == lock(), "unapproved generation")
    if private.exists() or (work / "images").exists():
        a, b = (sha(read(directory(p) / "manifest.json", LIMIT)) for p in (private, work / "images"))
    else:
        a, b = generate_batch(master, private, work / "images", dev=dev, approved=approved)
    verify_batch(private, work / "images", a, b, dev=dev)
    require(read(private / "seed.bin", 32) == master, "different retained master")
    j = stage(work, b, dev, freeze)
    require(freeze == sha(lock(dev)), "freeze changed")
    return descriptor(a, b, j, dev, freeze)


def commitment():
    obj = json.loads(read(HERE / STEPS[0], LIMIT))
    require(obj["id"] == "E019" and obj["freeze_sha256"] == sha(lock())
            and re.fullmatch("[a-f0-9]{64}", obj["master_sha256"])
            and re.fullmatch("[a-f0-9]{40}", obj["registered_at"]), "commitment mismatch")
    return obj


def check_master(master):
    require(len(master) == 32 and master != DEV and sha(master) == commitment()["master_sha256"],
            "invalid committed master")
    return master


def disclosed():
    tag = json.loads(read(HERE / "reveal.json", LIMIT))
    require(tag["prediction_sha256"] == sha(read(HERE / STEPS[2], LIMIT))
            and re.fullmatch("[a-f0-9]{40}", tag["sealed_at"]), "disclosure mismatch")
    return check_master(bytes.fromhex(tag["seed_hex"]))


def sealed(folder, dev, pin=None):
    """Bind the staged code, image list and seal to the owner lock before disclosure."""
    root = folder if dev else HERE
    work = folder / "work"
    frozen = read(root / "freeze.json", LIMIT)
    require(frozen == lock(dev), "source or environment mismatch")
    raw = read(root / STEPS[1], LIMIT)
    obj = json.loads(raw)
    expected = {k: sha(read(p, 1024 * 1024)) for k, p in predict_files().items()}
    job = sha(job_bytes(dev, obj["images"], expected, sha(frozen)))
    require(raw == encode(descriptor(obj["private"], obj["images"], job, dev, sha(frozen))),
            "wrong mode or input binding")
    evidence = ledger(work, job)
    require(read(work / "prediction.json", LIMIT) == evidence
            and not (work / "prediction.json.part").exists(), "unsealed")
    if pin is not None:
        require(sha(evidence) == pin and (dev or read(HERE / STEPS[2], LIMIT) == evidence),
                "unpublished or wrong prediction")
    return obj, evidence


def execute(action, rev=""):
    if action == "dev":
        folder = RUNTIME / "dev"
        put(folder / "freeze.json", lock(True))
        obj = generate(DEV, folder, True)
        put(folder / STEPS[1], encode(obj))
        print("dev input", sha(encode(obj)), "job", obj["job"])
        return
    if action == "freeze":
        put(FREEZE, lock())
        print("freeze", sha(lock()))
        return
    if action == "replay":
        require(read(FREEZE, LIMIT) == lock(), "wrong frozen environment")
        obj = generate(disclosed(), RUNTIME / "replay", False, approved=True)
        require(encode(obj) == read(HERE / STEPS[1], LIMIT), "public replay differs")
        print("replay job", obj["job"])
        return
    published(rev, ("draw", "prepare", "commit", "disclose").index(action))
    folder = RUNTIME / "formal"
    seed = folder / "draw.bin"
    if action == "draw":
        require(all(not (HERE / k).exists() for k in (*STEPS, "reveal.json")), "not a new batch")
        directory(folder, new=True).mkdir(parents=True, exist_ok=False)
        with seed.open("xb") as f:
            f.write(secrets.token_bytes(32))
        master = read(seed, 32)
        require(len(master) == 32 and master != DEV, "draw failed, stop")
        data = encode(dict(id="E019", master_sha256=sha(master), freeze_sha256=sha(lock()),
                           registered_at=rev))
        put(HERE / STEPS[0], data)
        print("commitment", sha(data))
        return
    if action == "prepare":
        obj = generate(check_master(read(seed, 32)), folder, False, approved=True)
        put(HERE / STEPS[1], encode(obj))
        print("input", sha(encode(obj)), "job", obj["job"])
        return
    obj, evidence = sealed(folder, False)
    if action == "commit":
        put(HERE / STEPS[2], evidence)
        print("prediction", sha(evidence))
        return
    require(read(HERE / STEPS[2], LIMIT) == evidence, "unpublished prediction")
    verify_batch(folder / "vault", folder / "work/images", obj["private"], obj["images"], dev=False)
    master = check_master(read(seed, 32))
    require(master == read(folder / "vault/seed.bin", 32), "seed linkage")
    data = encode(dict(seed_hex=master.hex(), prediction_sha256=sha(evidence), sealed_at=rev))
    put(HERE / "reveal.json", data)
    print("disclosure", sha(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("dev", "freeze", "draw", "prepare", "commit", "disclose", "replay"))
    p.add_argument("--published", default="")
    args = p.parse_args()
    execute(args.action, args.published)
