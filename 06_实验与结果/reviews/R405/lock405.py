"""R405 CPU-only inventory and chain of custody. No scoring, imports of trainers or labels."""
from pathlib import Path
import sys
import json
import time
import random
import hashlib
HERE = Path(__file__).resolve().parent
PUB, HOME = HERE.parent, HERE.parent/"R403"
sys.path.insert(0, str(PUB/"R402"))
from lock402 import (np, memory, require, load, save, read, sha, lf, plain, attest, SRC, ROLES,
                     KEYS, CROP, BAND, SHAPE, EYES, F, BM, FB, CX, CY, DELTA, LOCK, MANIFEST, proc)
from audit391 import digest, view_z

SEAL = "bc5ed7d485be5f9e89c89b4ca971ffd1d8ab7cd91e49f50301a11efc0bf78afa"
READY = "ef03c11e48a471c1dfee34cd6330e00ba102fdb0a32ed36041cc35d812a160fe"
BASE = ("group", "classic", "row", "pin", "free", "photo")
EXTRA = ("freeze", "gray", "mean", "double", "mix")
JOBS = BASE+EXTRA
LABELS = ("p", "q", "s", "a", "c")
DIMS = (3, 4, 3, 1, 1)
RATES = (.035, .006, .018, .04, .035)
PINS = ("PLAN.md", "FREEZE.md", "synthetic.py", "synthetic.json", "metrics.py")
CORE = ("refine82.py", "refine82_io.py", "refine82_run.py", "refine82_check.py", "stereo78.py",
        "stereo78_read.py", "field.py")


def origin(method):
    require(method in JOBS, "job")
    return "group" if method in EXTRA else method


def inventory():
    ready, pred, replay, reports = [read(HOME/(k+".json")) for k in ("ready", "predictions", "audit", "metrics")]
    require(sha(HOME/"predictions.json") == replay["seal"] == reports["seal"] == SEAL
            and pred["ready"] == sha(HOME/"ready.json") == READY, "public identity")
    require(ready["source"] == MANIFEST and ready["lock"] == LOCK and ready["seed"] == 78
            and ready["steps"] == 60 and ready["rates"] == list(RATES) and ready["tau_m"] == .01
            and ready["weight"] == (4/255)**2 and set(ready["roles"]) == set(ROLES), "protocol")
    paths = [SRC/k for k in CORE]+[HOME/k for k in PINS]
    paths.extend((SRC.parent/"stereo_gs/render41.py", SRC.parent/"official_probe/evidence.json",
                  PUB/"R387/evidence.py", PUB/"R384/support.json"))
    require(ready["programs"] == {p.name: sha(p) for p in paths}, "source hash")
    upstream = read(PUB/"R401/manifest.json")["files"]
    copies = ["camera.json", "native.npz", "peaks.npz"]
    copies.extend(r+"/"+s+".npz" for r in ROLES for s in ("direct", "seed"))
    files = pred["files"]
    require(all(upstream[k] == files[k] for k in copies), "changed input")
    suffix = ("", "_params", "_left", "_right")
    names = set(copies) | {r+"/initial"+s+".npz" for r in ROLES for s in suffix}
    require(set(ready["files"]) == names and all(files[k] == ready["files"][k] for k in names)
            and files["ready.json"] == READY, "initial list")
    names.add("ready.json")
    runs = []
    for b in (0, 1):
        order = list(JOBS)
        random.Random(82000+b).shuffle(order)
        require(ready["orders"][b] == order, "shuffle")
        names.add(f"b{b}.json")
        for method in order:
            k = f"b{b}/{method}"
            runs.append(k)
            names.update(k+"/final"+s+".npz" for s in suffix)
            names.update(k+"/"+n for n in ("states.npy", "adam.npz", "complete.json", "history.npz"))
            require(pred["runs"][k] == files[k+"/complete.json"], "missing execution")
    require(set(names) == set(files) and len(files) == replay["files"] == 248
            and set(ready["initial"]) == set(reports["initial"]) == set(ROLES)
            and set(runs) == set(pred["runs"]) == set(reports["end"]) == set(replay["trajectories"])
            and set(replay["replay"]) == set(ROLES) | set(runs), "required readouts")
    return ready, pred, replay, reports


def material(root, full):
    ready, pred, replay, reports = inventory()
    source = attest(root)
    base = plain(root/"R403")
    require(sha(base/"predictions.json") == SEAL and sha(base/"ready.json") == READY
            and ready["inputs"] == read(base/"camera.json")["input_hashes"], "R403")
    total = 0
    for name, expected in pred["files"].items():
        path = base/name
        plain(path.parent)
        plain(path.parent.parent)
        if full or not name.endswith(("states.npy", "adam.npz", "history.npz")):
            require(sha(path) == expected, "file "+name)
        total += path.stat().st_size
    require(total == replay["bytes"], "size")
    result = {}
    for b, order in enumerate(ready["orders"]):
        block = read(base/f"b{b}.json")
        require(block["order"] == order and set(block["runs"]) == set(order), "order")
        for m in order:
            k = f"b{b}/{m}"
            rec = read(base/k/"complete.json")
            r = origin(m)
            require(block["runs"][m] == pred["runs"][k] and rec["name"] == m and rec["origin"] == r
                    and rec["start"] == ready["files"][r+"/initial_params.npz"]
                    and rec["steps"] == 60 and rec["seed"] == 78
                    and rec["method"] == (m if m in EXTRA else "base"), "restart "+k)
            result[k] = dict(origin=r, params=rec["start"], method=rec["method"])
    identity = dict(ready=READY, predictions=SEAL, trained=result, files=len(pred["files"]),
                    bytes=total, programs=len(ready["programs"]), inputs=source[0],
                    order=ready["orders"], previous=sha(PUB/"R402/seal.json"))
    return identity, source, ready, replay, reports


def work(root, stage, fn):
    require(root.name == "通用立体开发" and root.parent.name == "04_训练输出"
            and root.parent.parent.name == "local", "root")
    out = root/"R405"
    for p in (out, root, root.parent, root.parent.parent):
        plain(p)
    if stage == "identity":
        out.mkdir()
    start = time.perf_counter()
    event = dict(stage=stage)
    with (out/(stage+".jsonl")).open("x", encoding="utf8", newline="\n") as f:
        def record(state):
            item = dict(**event, state=state, seconds=round(time.perf_counter()-start, 4),
                        peak_bytes=int(proc.memory_info().peak_wset))
            f.write(json.dumps(item, sort_keys=True)+"\n")
            f.flush()
            print(item, flush=True)
        record("start")
        try:
            fn(root, out, event)
            memory()
        except BaseException as exc:
            record(type(exc).__name__)
            raise
        record("ok")


def verify_identity(root, out, event):
    event["gate"] = "source_and_prediction"
    identity = material(root, True)[0]
    save(out/"identity.json", identity)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("lock405.py ROOT")
    work(Path(sys.argv[1]), "identity", verify_identity)
