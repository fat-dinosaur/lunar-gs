"""E024 owner only. Reuse the E016 camera and batch format with a fresh master."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "01_基础知识"
DATA = ROOT / "04_月球数据"
ALG = ROOT / "05_算法代码"
R068 = ROOT / "06_实验与结果/reviews/R068"
sys.path[:0] = list(map(str, (HERE, BASE, DATA, ALG, R068)))

from predict24 import LIMIT, job_bytes, ledger, put, source, load_data, pack, infer, output, verify
from paired_batch import verify_batch, verify_inputs
from paired_batch.public import directory, encode, read, require, sha

PLAN = ROOT / "06_实验与结果/protocols/E024_实施.md"
FREEZE = HERE / "freeze.json"
RUNTIME = ROOT / "local/external/E024"
STEPS = ("commitment.json", "input.json", "prediction.json")
DEV = bytes(range(32))


def predict_files():
    files = {"code/predict24.py": HERE / "predict24.py", "code/model24.py": HERE / "model24.py",
             "code/geometry68.py": R068 / "geometry68.py"}
    require(sha(read(files["code/geometry68.py"], LIMIT)) ==
            "e0b81bb6695dc27ec1745e27cb6e99b9d27656c6e78da25a53e2185c0c44225b", "R068 source")
    for folder, pkg, modules in (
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
    paths = [*predict_files().values(), HERE / "custodian24.py", HERE / "score24.py",
             HERE / "audit24.py", HERE / "test24.py", HERE / "INTERFACE.md", HERE / "README.md",
             DATA / "paired_batch/custody.py", DATA / "paired_relief/__init__.py",
             DATA / "paired_relief/sensor.py", DATA / "paired_relief/PLAN.md", R068 / "proof.md",
             BASE / "shape_continuum/EXTRA.md", BASE / "shape_continuum/PLAN.md",
             BASE / "shape_continuum/__init__.py", BASE / "shape_continuum/kernel.py",
             BASE / "shape_continuum/proof.md", BASE / "shape_evidence/proof.md",
             ROOT / "06_实验与结果/protocols/E019_实施.md"]
    if not dev:
        require(read(PLAN, 1024 * 1024).strip(), "missing E024 plan")
        paths.append(PLAN)
    return {p.relative_to(ROOT).as_posix(): sha(read(p, 1024 * 1024)) for p in paths}


def lock(dev=False):
    software = dict(python=platform.python_version(), os=platform.system(),
                    numpy=version("numpy"), scipy=version("scipy"))
    return encode(dict(id="E024", inputs=sources(dev), software=software, dev=dev,
                       protocol="development-only" if dev else PLAN.relative_to(ROOT).as_posix(),
                       groups=4 if dev else 64, scenes_per_group=8,
                       methods=["soft", "shift_fixed", "shift"], joint_thresholds=[48, 8, 4]))


def published(rev, n):
    """Formal owner only, check that each preceding stage is on public main."""
    require(n in range(5) and re.fullmatch("[a-f0-9]{40}", rev), "published milestone")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects", *args])

    require(read(FREEZE, LIMIT) == lock(), "not frozen")
    result = git("ls-remote", "origin", "refs/heads/main").decode().split()
    require(len(result) == 2 and result[1] == "refs/heads/main", "origin main")
    git("merge-base", "--is-ancestor", rev, result[0])
    audit_history(git, rev, n)

    if n:
        first = commitment()["registered_at"]
        git("merge-base", "--is-ancestor", first, rev)
        require(not git("ls-tree", "-z", first, "--", (HERE/STEPS[0]).relative_to(ROOT).as_posix()),
                "registration must precede commitment")
        require(git("show", first+":"+FREEZE.relative_to(ROOT).as_posix()) == lock(), "registration")
    if n == 4:
        sealed_at = json.loads(read(HERE/"reveal.json", LIMIT))["sealed_at"]
        require(re.fullmatch("[a-f0-9]{40}", sealed_at), "sealed milestone")
        git("merge-base", "--is-ancestor", sealed_at, rev)
        require(not git("ls-tree", "-z", sealed_at, "--", (HERE/"reveal.json").relative_to(ROOT).as_posix()),
                "prediction publication must precede disclosure")
        require(git("show", sealed_at+":"+(HERE/STEPS[2]).relative_to(ROOT).as_posix())
                == read(HERE/STEPS[2], LIMIT), "pre-disclosure prediction")
    for key, digest in sources().items():
        require(sha(git("show", rev + ":" + key)) == digest, "published sources differ")


def audit_history(git, rev, n):
    """Require a separate public ancestor for each milestone, in order."""
    chain = (FREEZE, *(HERE / k for k in (*STEPS, "reveal.json")))
    names = [p.relative_to(ROOT).as_posix() for p in chain]
    previous = None
    for i in range(n+1):
        commit = git("log", "-1", "--format=%H", rev, "--", names[i]).decode().strip()
        require(re.fullmatch("[a-f0-9]{40}", commit) and previous != commit, "merged milestones")
        if previous:
            git("merge-base", "--is-ancestor", previous, commit)
        for j in range(i+1):
            expected = read(chain[j], LIMIT)
            require(git("show", commit+":"+names[j]) == expected == git("show", rev+":"+names[j]),
                    "unpublished or inconsistent milestone")
        if i+1 < len(chain):
            require(not git("ls-tree", "-z", commit, "--", *names[i+1:]), "premature release")
        previous = commit
    if n+1 < len(chain):
        require(not git("ls-tree", "-z", rev, "--", *names[n+1:]), "unexpected later milestone")


def commitment_pin(dev):
    return None if dev else sha(read(HERE / STEPS[0], LIMIT))


def stage(work, image_pin, dev, freeze):
    verify_inputs(work / "images", image_pin, dev=dev)
    files = predict_files()
    for name, path in files.items():
        put(work / name, read(path, 1024 * 1024))
    code = source(work)
    require(code == {k: sha(read(p, 1024 * 1024)) for k, p in files.items()}, "staging error")
    raw = job_bytes(dev, image_pin, code, freeze, commitment_pin(dev))
    put(work / "job.json", raw)
    verify(work, sha(raw))
    return sha(raw)


def descriptor(private, images, job, dev, freeze):
    return dict(id="E024", dev=dev, private=private, images=images, job=job,
                commitment_sha256=commitment_pin(dev),
                freeze_sha256=freeze, groups=4 if dev else 64, scenes=32 if dev else 512)


def generate(master, folder, dev, *, approved=False):
    private, work = folder/"vault", folder/"work"
    freeze = sha(lock(dev))
    require(type(dev) is bool and (dev == (master == DEV)), "wrong master class")
    if not dev:
        require(approved is True and read(FREEZE, LIMIT) == lock(), "unapproved generation")
        check_master(master)
    # Same E016 byte producer. Publish canonical manifests last; a crash can only
    # resume files identical to the registered draw or strict prefixes thereof.
    from paired_batch.custody import _materialize
    hidden, visible, _ = _materialize(master, dev)
    for base, files in ((private, hidden), (work/"images", visible)):
        if os.path.lexists(base):
            present = {p.name for p in directory(base).iterdir()}
            if "manifest.json" in present:
                require(present == set(files), "incomplete sealed inputs")
            require(all(k.removesuffix(".part") in files for k in present), "extra input")
        for name, raw in files.items():
            put(base/name, raw)
    a, b = sha(hidden["manifest.json"]), sha(visible["manifest.json"])
    verify_batch(private, work/"images", a, b, dev=dev)
    require(read(private/"seed.bin", 32) == master, "different retained master")
    j = stage(work, b, dev, freeze)
    require(freeze == sha(lock(dev)), "freeze changed")
    return descriptor(a, b, j, dev, freeze)


def commitment():
    raw = read(HERE / STEPS[0], LIMIT)
    obj = json.loads(raw)
    require(raw == encode(dict(id="E024", freeze_sha256=sha(lock()), registered_at=obj["registered_at"],
                               master_sha256=obj["master_sha256"]))
            and re.fullmatch("[a-f0-9]{64}", obj["master_sha256"])
            and re.fullmatch("[a-f0-9]{40}", obj["registered_at"]), "commitment mismatch")
    return obj


def check_master(master):
    require(len(master) == 32 and master != DEV and sha(master) == commitment()["master_sha256"],
            "invalid committed master")
    return master


def disclosed():
    raw = read(HERE / "reveal.json", LIMIT)
    tag = json.loads(raw)
    require(raw == encode(tag) and set(tag) == {"id", "input_sha256", "commitment_sha256",
            "prediction_sha256", "seed_hex", "sealed_at"} and re.fullmatch("[a-f0-9]{64}", tag["seed_hex"]),
            "disclosure schema")
    require(read(FREEZE, LIMIT) == lock() and tag["id"] == "E024"
            and tag["input_sha256"] == sha(read(HERE / STEPS[1], LIMIT))
            and tag["commitment_sha256"] == sha(read(HERE / STEPS[0], LIMIT))
            and tag["prediction_sha256"] == sha(read(HERE / STEPS[2], LIMIT))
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
    require(all(re.fullmatch("[a-f0-9]{64}", obj[k]) for k in ("images", "private")), "input pins")
    expected = {k: sha(read(p, 1024 * 1024)) for k, p in predict_files().items()}
    job = sha(job_bytes(dev, obj["images"], expected, sha(frozen), commitment_pin(dev)))
    require(raw == encode(descriptor(obj["private"], obj["images"], job, dev, sha(frozen))),
            "wrong mode or input binding")
    evidence = ledger(work, job)
    require(read(work / "prediction.json", LIMIT) == evidence
            and not (work / "prediction.json.part").exists(), "unsealed")
    if pin is not None:
        require(sha(evidence) == pin and (dev or read(HERE / STEPS[2], LIMIT) == evidence),
                "unpublished or wrong prediction")
    return obj, evidence


def public_recheck(folder, obj, evidence):
    """Pre-publication deterministic replay, without touching any hidden terrain."""
    from audit24 import anonymous
    work = folder/"work"
    images = json.loads(read(work/"images/manifest.json", LIMIT))
    hashes = json.loads(evidence)["predictions"]
    require(images.keys() == hashes.keys(), "unpaired work")
    for i, (k, image_sha) in enumerate(images.items(), 1):
        result = infer(*load_data(work/"images"/(k+".npz"), image_sha))
        raw = pack(result)
        anonymous(result, output(raw)[1])
        require(sha(raw) == hashes[k] and read(work/"output"/(k+".npz"), LIMIT) == raw,
                "prediction changed "+k)
        if i % 32 == 0:
            print("rechecked", i, flush=True)
    require(ledger(work, obj["job"]) == evidence, "changed during replay")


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
        import secrets
        with seed.open("xb") as f:
            require(f.write(secrets.token_bytes(32)) == 32, "short draw")
            f.flush()
            os.fsync(f.fileno())
        master = read(seed, 32)
        require(len(master) == 32 and master != DEV, "draw failed, stop")
        data = encode(dict(id="E024", master_sha256=sha(master), freeze_sha256=sha(lock()),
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
        public_recheck(folder, obj, evidence)
        require(sealed(folder, False) == (obj, evidence), "changed during audit")
        put(HERE / STEPS[2], evidence)
        print("prediction", sha(evidence))
        return
    require(read(HERE / STEPS[2], LIMIT) == evidence, "unpublished prediction")
    verify_batch(folder / "vault", folder / "work/images", obj["private"], obj["images"], dev=False)
    master = check_master(read(seed, 32))
    require(master == read(folder / "vault/seed.bin", 32), "seed linkage")
    data = encode(dict(id="E024", seed_hex=master.hex(), prediction_sha256=sha(evidence),
                       input_sha256=sha(encode(obj)), commitment_sha256=sha(read(HERE/STEPS[0], LIMIT)),
                       sealed_at=rev))
    put(HERE / "reveal.json", data)
    print("disclosure", sha(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("dev", "freeze", "draw", "prepare", "commit", "disclose", "replay"))
    p.add_argument("--published", default="")
    args = p.parse_args()
    require(bool(args.published) == (args.action in ("draw", "prepare", "commit", "disclose")),
            "supply --published only for the four public transitions")
    execute(args.action, args.published)
