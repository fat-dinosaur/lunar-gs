"""R376 只读封存核验。仅复算已签的形状、斜率与双眼一致性，不生成匹配预测。"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
EXP = REV.parent
ROOT = EXP.parent
EG = ROOT/"05_算法代码/ellipsoid_gs"
REC = EXP/"records"
NOW = "5650646426b6065f717f4b6eea5e69d8d494eb2f187f8125046616df9c3771a2"
OLD = "b9a72e24b5470eb25fd1887d249c0c79840b820ec3c4e06c09c6801a16dd056c"
PHOTO = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
SHAPES = ("trained", "flip", "ordered", "thin", "neutral", "median")
CTRL = {"trained": "field", "photo": "photo", "zero": "zero"}
DIAG = ("trained", "ordered", "photo", "zero")
ARMS = (*SHAPES, "photo", "zero", *(k+"_"+s for s in ("admit", "endpoints") for k in DIAG))
SH = (385, 1281)


def need(ok, key):
    if not ok:
        raise ValueError(key)


def eq(a, b, key):
    need(np.array_equal(a, b, equal_nan=True), key)


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(**data):
    f = io.BytesIO()
    np.savez(f, **data)
    return f.getvalue()


def count(x):
    return int(np.count_nonzero(x))


def read(run, doc, name, keys):
    b = (run/(name+".npz")).read_bytes()
    need(hashlib.sha256(b).hexdigest() == doc["files"][name+".npz"], "drift "+name)
    with np.load(io.BytesIO(b), allow_pickle=False) as data:
        need(all(data.files.count(k) == 1 for k in keys.split()), "fields "+name)
        return tuple(data[k] for k in keys.split())


def seals(run, prev, photo):
    need(sha(REC/"E075/predictions.json") == sha(run/"predictions.json") == NOW, "E075")
    need(sha(REC/"E074/predictions.json") == sha(prev/"predictions.json") == OLD, "E074")
    doc, prior = load(run/"predictions.json"), load(prev/"predictions.json")
    conf, inputs = doc["config"], doc["inputs"]
    identity = {k: dict(slope=k.partition("_")[0], policy=k.partition("_")[2] or "strict")
                for k in ARMS}
    need(conf["stage"] == "prediction_only" and conf["shape"] == list(SH)
         and conf["device"] == "cpu" and conf["threads"] == 1 and conf["arms"] == identity
         and not doc["disabled"] and doc["identity"] == CTRL and set(doc["counts"]) == set(ARMS),
         "arm identity")
    need(inputs["photo"] == prior["config"]["photo"] == sha(photo) == PHOTO, "image")
    need(len(conf["code"]) == 23 and len(doc["files"]) == 71, "inventory sizes")
    for path, h in conf["code"].items():
        need(sha(ROOT/path) == h, "source "+path)
    for path, h in {"R359/score359.py":"236abf994585d4ea9b2932447f00616cde66bea07733736011ef6f4fa3d4ec44",
                    "R364/audit74.py":"d8e53ad1f6f0331b91907ac25f121f17454c490ce7870d9f86a4575510189459",
                    "R365/score365.py":"6403d8b57ff226dc240e5d308b9a25c4d55e0a0cb26a78f1623ef1624801766d",
                    "R372/check_lock.py":"ed89c56e808bdc6e9dc8556ee7b4f96a6265b075f37aaea563ff3a491b953f13"}.items():
        need(sha(REV/path) == h, "audit source "+path)
    inventory = {p.relative_to(run).as_posix(): sha(p) for p in run.rglob("*")
                 if p.is_file() and p != run/"predictions.json"}
    need(inventory == doc["files"], "artifact set")
    need(doc["geometry"] == load(run/"geometry.json"), "geometry")
    for k, h in inputs["E074"].items():
        need((OLD if k == "predictions.json" else prior["files"][k]) == h == sha(prev/k), k)
    ref = load(REC/"E073/predictions.json")["files"]
    for k, h in inputs["E073"].items():
        sub = "field_input/"+Path(k).name
        need(ref["zer/"+k] == prior["files"][sub] == h == sha(prev/sub), sub)
    for k in ("common_bank.npz", "original.npz", "zer.npz"):
        need(inventory[k] == inputs["E074"][k], k)
    for a, b in CTRL.items():
        for tail in ("", "_trace", "_samples"):
            need(inventory[a+tail+".npz"] == inputs["E074"][b+tail+".npz"], "control "+a+tail)
    return doc, prior


def geometry(run, prev, doc):
    sys.path[:0] = [str(EG), str(REV/"R368")]
    import predict75_fields as check
    import field
    import lift74
    import orbit75
    import audit as ref
    import replay as rays
    old = load(REV/"R368/results.json")
    src = field.read(prev/"field_input/final.npz")
    cam = load(prev/"field_input/settings.json")["camera"]
    need(old["source"] == doc["inputs"]["E073"]["adaptive/final.npz"]
         and old["settings"] == doc["inputs"]["E073"]["settings.json"], "R368 source")
    C = rays.decode(src)
    B = ref.spectrum_check(src, C, cam)
    reference = [rays.raster(src, C, cam, eye) for eye in (0, 1)]
    out = {}
    for name in SHAPES:
        # 仅在内存按原公式还原材料指纹，不形成新视差或写出场。
        if name == "median":
            value, state, action = check.median_field(src, cam)
            hashes = doc["files"]
        else:
            state, action = orbit75.update(src, cam, name)
            hashes = doc["inputs"]["R368"]
            need(hashes[name+"/final.npz"] == old["arms"][name]["field_sha256"]
                 and hashes[name+"/lift.npz"] == old["arms"][name]["maps_sha256"], "upstream")
        data = pack(**state)
        actions = dict(id=src["id"], **action)
        need(hashlib.sha256(data).hexdigest() == hashes[name+"/final.npz"] and
             hashlib.sha256(pack(**actions)).hexdigest() == hashes[name+"/actions.npz"], name+" intervention")
        maps = lift74.lift(io.BytesIO(data), cam)
        need(hashlib.sha256(pack(**maps)).hexdigest() == hashes[name+"/lift.npz"], name+" lift")
        eq(maps["volume"], read(run, doc, name, "slopes")[0], "volume "+name)
        P = rays.decode(state)
        report = doc["geometry"][name]
        if name == "median":
            physical = check.median_check(src, C, state, P, cam, actions, B, value)
        else:
            physical = ref.physical(src, C, state, P, cam, actions, name, B)
        applied = action["applied"]
        need(physical["passed"] and physical == report["physical"], name+" physical")
        need(count(applied) == report["applied"] and
             len(applied) == report["total"] == len(src["id"]) == 13580, "actions")
        rel = np.linalg.norm(P-C, axis=(1, 2))/np.linalg.norm(C, axis=(1, 2))
        changed = count(rel > 1e-6)
        need(changed == report["changed_relative_1e6"] and report["passed"], "change")
        need(changed >= {"flip": .50, "ordered": .95, "thin": .95, "median": .95}.get(
            name, 0)*len(applied), name+" intervention rate")
        for k in ("xyz", "alpha", "gray", "id", "parent", "born"):
            eq(src[k], state[k], k)
        if name == "flip":
            rho, other = rays.parameters(src, C, cam)[0], rays.parameters(state, P, cam)[0]
            need(np.all((rho == 0) | ~applied | (rho*other < 0)), "flip sign")
        t = check.thickness(src, C, state, P, cam, applied)
        need(t == report["thickness"], "thickness")
        for i, eye in enumerate(("left", "right")):
            test = ref.compare_eye(src, C, reference[i], state, P, cam, i)
            need(test["passed"] and test == report[eye], name+" "+eye)
            if name == "flip":
                need(t[eye]["applied"]["normalized_variance_delta"]["max"] <= 2e-4,
                     "flip width")
        out[name] = dict(applied=count(applied), changed=changed, preserved=len(applied)-count(applied))
        print("geometry OK", name, changed, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("photo", type=Path)
    a = p.parse_args()
    lock, _ = seals(a.run, a.previous, a.photo)
    print("source hashes OK", flush=True)
    geometry(a.run, a.previous, lock)
