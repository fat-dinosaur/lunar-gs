"""R048. Offline replay of the released synthetic E016 cohort only."""
import hashlib
import hmac
import importlib.metadata
import io
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

for name in ("MKL", "OPENBLAS", "OMP", "NUMEXPR", "BLIS"):
    os.environ[name + "_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "local" / "r048"
PKG = HERE.parents[1] / "replication" / "E016"
DATA = ROOT / "04_月球数据"
ALG = ROOT / "05_算法代码"
sys.path[:0] = [str(DATA), str(ALG)]
REVS = {
    "freeze": "54a9c81a20c2d350e81a19d79676e61afd337464",
    "commitment": "3eeda0ad13e7c8bf9d07c928b8dd484c4db64b91",
    "input": "70da6d8f9f4334ed0c23ca94f2af0898c07b26b3",
    "prediction": "d96bf38f4cfa28a3bb4d8b6a54915c26b2b7df01",
    "reveal": "4260f0533b687043653d14c45a860011ed9bae13",
}
LEVELS = "a_pit a_hill b_pit b_hill weak_pit weak_hill null_pit null_hill".split()
KEYS = "initial lower upper gs guard boundary proposed1 direct1 projected risk proposed direct".split()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(x, y, msg):
    need(np.array_equal(x, y), msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", *args], cwd=ROOT)


def published():
    docs = {}
    last = None
    for name, rev in REVS.items():
        path = PKG / (name + ".json")
        if last:
            git("merge-base", "--is-ancestor", last, rev)
        last = rev
        raw = git("show", rev + ":" + path.relative_to(ROOT).as_posix())
        docs[name] = json.loads(raw)
        need(raw == path.read_bytes() == pack(docs[name]), name)
    f, c, i, p, r = docs.values()
    versions = dict(os=platform.system(), python=platform.python_version(),
                    **{n: importlib.metadata.version(n) for n in ("numpy", "scipy", "torch")})
    need(f["software"] == versions and len(f["inputs"]) == 22 and f["groups"] == 64, versions)
    for path, pin in f["inputs"].items():
        need(sha((ROOT / path).read_bytes()) == pin, path)
    master = bytes.fromhex(r["seed_hex"])
    need(len(master) == 32 and master != bytes(range(32)), "mode")
    need(c == dict(id="E016", freeze_sha256=sha(pack(f)), registered_at=REVS["freeze"],
                   master_sha256=sha(master)), "commitment")
    need(r["sealed_at"] == REVS["prediction"] and r["prediction_sha256"] == sha(pack(p)), "seal")
    code = {}
    for path, pin in f["inputs"].items():
        file = Path(path)
        if file.name == "predict16.py":
            code["code/predict16.py"] = pin
        elif file.suffix == ".py" and (file.parts[0] == ALG.name or
                                       (file.parent.name == "paired_batch" and file.stem != "custody")):
            code["code/" + "/".join(file.parts[1:])] = pin
    job = dict(schema="E016.isolated.1", constructed_nonempty=True, dev=False,
               prediction=code, image_pin=i["images"])
    need(len(code) == 13 and sha(pack(job)) == i["job"] and i["groups"] == 64
         and i["dev"] is False, "job")
    need(p == dict(schema="E016.prediction.1", dev=False, job_sha256=i["job"],
                   image_sha256=i["images"], predictions=p["predictions"]), "ledger")
    return master, i, p["predictions"]


def cohort():
    master, inp, ledger = published()
    from paired_relief import generate
    from paired_batch.public import archive
    version = "E016/paired_batch/v1"
    ranked = {}
    y, x = np.indices((33, 33))
    for g in range(64):
        scenes = generate(master, g)  # integer forward checks executed before any inference
        need([s["level"] for s in scenes] == LEVELS, g)
        h = scenes[1]["truth_m"] - scenes[0]["initial_m"]
        need(h.min() == 0 < h.max(), g)
        same(scenes[6]["codes"], scenes[7]["codes"], "null")
        for j, s in enumerate(scenes):
            meta = s["metadata"]
            b, dx, dy = meta["plane_64"]
            z = s["initial_m"]
            same(z, scenes[0]["initial_m"], "shared")
            same(z * 64, b + dx * (x-16) + dy * (y-16), "plane")
            t = s["truth_m"]
            same(t, z + (1 if j % 2 else -1) * h, "pair")
            need(abs(t).max() <= 4 and abs(np.diff(t)).max() <= .25, "truth domain")
            msg = (version + "/formal/").encode() + g.to_bytes(8, "big") + b"/" + s["level"].encode()
            key = hmac.digest(master, msg, "sha256")
            need(key not in ranked, "anonymous tie")
            ranked[key] = (g, s)
    ordered = {f"{j:04}": ranked[key] for j, key in enumerate(sorted(ranked), 1)}
    public, hidden, mapping = {}, {"seed.bin": sha(master)}, {}
    for k, (g, s) in ordered.items():
        public[k] = sha(archive(codes=s["codes"], initial_m=s["initial_m"]))
        hidden[k + ".npz"] = sha(archive(truth_m=s["truth_m"]))
        mapping[k] = dict(group=g, level=s["level"], metadata=s["metadata"])
    hidden["mapping.json"] = sha(pack(mapping))
    priv = dict(mode="formal", version=version, image_pin=sha(pack(public)), files=hidden)
    need(sha(pack(priv)) == inp["private"] and priv["image_pin"] == inp["images"], "inputs")
    need(len(ledger) == 512 and ledger.keys() == ordered.keys(), "incomplete ledger")
    return ordered, public, ledger


def readback(k, pin, z):
    from paired_batch.public import archive, read
    raw = read(CACHE / (k + ".npz"), 110000)
    need(sha(raw) == pin, "prediction " + k)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        need(f.files == sorted(KEYS), k)
        out = dict(f)
    need(all(a.shape == (33, 33) and a.dtype == "<f8" and np.isfinite(a).all()
             for a in out.values()) and archive(**out) == raw, "schema " + k)
    same(out["initial"], z, "plane " + k)
    return out


def replay(resume):
    ordered, public, ledger = cohort()
    from paired_batch.public import archive, directory
    print("sources, seed, job, images, private: OK", flush=True)
    if not CACHE.exists():
        directory(CACHE, new=True).mkdir(parents=True)
    directory(CACHE)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    from guarded_relief import predict
    n = 0
    for k, (_, s) in ordered.items():
        path = CACHE / (k + ".npz")
        if not (resume and path.exists()):
            c, z = s["codes"].copy(), s["initial_m"].copy()
            out = predict(c, z, verified_nonempty=True)
            need(sha(archive(codes=c, initial_m=z)) == public[k], "input mutated")
            raw = archive(**out)
            need(sha(raw) == ledger[k], "mismatch " + k)
            if not path.exists():
                with path.open("xb") as dest:
                    dest.write(raw)
            n += 1
        readback(k, ledger[k], s["initial_m"])
        if int(k) % 32 == 0 or k == "0001":
            print(k, "verified", flush=True)
    need(published()[2] == ledger, "source drift")
    print("computed", n, "verified", len(ledger))


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--resume"]), "optional --resume only")
    replay(bool(sys.argv[1:]))
