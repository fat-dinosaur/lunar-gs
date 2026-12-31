"""R392 / E080 CPU 输入、等价、资源和封存规则。仅接已通过的 R399 清单。"""
import random
import shutil

import train76_core as c
from train76_core import sha, load, write, arrays, pack, read, files, need
import numpy as np

HOME = c.EX/"reviews/R392"
CAND = c.REC/"E080/candidates.json"
CHOICE = c.EX/"reviews/R399/selection.json"
PUBLIC = c.REC/"E080/predictions.json"
E77 = c.REC/"E077/predictions.json"
PIN = "83595bb66bb155efe2f454dddb6761c6981b4b746496e194a912cf7d84204e80"
FIRST = "82c7a549a491b912a7193f1e87a31cc17b9d6f69297707fc5e60eb20524b4d60"
ROLES = ("keep", "guard", "ncc", "joint", "flat", "front", "color", "ncc_raw")
ORDER = ("keepA", "keepB", *ROLES[1:])
SIDES = ("_view", "_right")
STEPS = 30
BLOCKS = 8
N = 13580


def equal(a, b):
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and
                                        np.array_equal(a[k], b[k]) for k in a)


def prefix(base, full):
    n = len(base["id"])
    need(base.keys() == full.keys(), "prefix keys")
    for key, a in base.items():
        b = full[key][:n]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
             "prefix "+key)


def mask_bounds(k, state):
    s = np.log(state["scale"].astype(float))
    d = k.fx*k.base/state["xyz"][:, 2].astype(float)
    return np.column_stack([(d < 48) | (d > 396), (s < -11) | (s > -1.5)])


def old_mask(k, base, state):
    before, after = mask_bounds(k, base), mask_bounds(k, state)
    need(np.array_equal(after[:len(before)], before) and not after[len(before):].any(),
         "physical boundary identity")
    return int(after.any(1).sum())


def nearby(k, state, n=N):
    xyz = state["xyz"].astype(float)
    uv, d = k.project(xyz), k.fx*k.base/xyz[:, 2]
    return np.array([((np.linalg.norm(uv[:n]-uv[i], axis=1) <= 1.) &
                      (abs(d[:n]-d[i]) <= 1.)).any() for i in range(n, len(d))], bool)


def check_field(k, parent, state, rows):
    n = len(parent["id"])
    prefix(parent, state)
    need(c.validate(state) == n+len(rows), "admission length")
    need(np.array_equal(state["id"][n:], int(parent["id"].max())+1+np.arange(len(rows))) and
         (state["parent"][n:] == -1).all() and (state["born"][n:] == 121).all(), "new lineage")
    for key, lo, hi in (("alpha", 1.e-5, .95), ("gray", .0002, .9998)):
        low, high = np.array([lo, hi], dtype=state[key].dtype)
        a = state[key][n:]
        need(((a >= low) & (a <= high)).all(), "new material")
    for i, row in enumerate(rows):
        need(row["order"] == i and row["gain"] > 0 and
             all(float(state[t][n+i]) == row[t] for t in ("alpha", "gray")), "write order")
    old_mask(k, parent, state)
    s = np.log(state["scale"].astype("f4"))
    d = np.float32(k.fx*k.base)/state["xyz"][:, 2].astype("f4")
    need(not any(t.any() for t in c.bounds(np.column_stack((d, d, d)), s)), "fp32 CPU")
    return c.geometry(k, state)[1]


def code():
    paths = [c.HERE/f for f in ("train80.py", "train80_core.py", "verify80.py")]
    paths += [HOME/f for f in ("PLAN.md", "FREEZE.md", "synthetic.py")]
    paths += [E77, CAND, CHOICE, HOME.parent/"R383/audit.py"]
    return {p.relative_to(c.ROOT).as_posix(): sha(p) for p in paths}


def upstream(photo, src, lock):
    need(sha(CAND) == PIN == sha(lock/"candidates.json") and
         sha(CHOICE) == FIRST == sha(lock/"selection.json"), "R399 signature")
    import birth80
    birth80.verify(lock)
    d, ready = load(CAND), load(CHOICE)
    cfg = d["config"]
    need(len(d["files"]) == 180 and len(ready["files"]) == 154 and len(cfg["code"]) == 30
         and cfg["key"] == "checked-int64-v1" and tuple(cfg["methods"]) == ROLES and
         cfg["experiment"] == "E080" and d["parent_error"] <= 1.e-7, "CPU status")
    instrument = load(E77)["config"]
    # 只核 E077 所锁定的仪器和源定义，不访问旧实验的预测场。
    for path, value in instrument["code"].items():
        if path.startswith("05_算法代码/"):
            need(sha(c.ROOT/path) == value, "training code "+path)
    pre = c.inputs()
    need(pre["source"] == cfg["source"] == instrument["source"] and
         pre["photo"] == cfg["photo"] == instrument["photo"] == sha(photo) and
         cfg["camera"] == instrument["camera"] == load(src/"camera.json")["camera"] and
         all(sha(src/name) == val for name, val in cfg["source"].items()), "raw source")
    need(instrument["seed"] == c.SEED == 62 and instrument["steps"] == STEPS, "instrument")
    k = c.Rig(**cfg["camera"])
    _, valid, mask = c.photos(photo, k, cfg["photo"])
    need(valid.sum((1, 2)).tolist() == cfg["valid"] and
         instrument["loss_mask"] == mask.sum((1, 2)).tolist() == [351505, 351505], "masks")
    return k, d, instrument


def admit(k, parent, lock, name, info):
    sub = lock/name
    state = read(sub/"state.npz")
    proof = load(sub/"diagnostic.json")
    need(proof["tolerance"] == 1.e-7 and proof == info["diagnostic"], "threshold")
    for key, limit in (("A", 0.), ("B", 1.e-7)):
        diag = proof[key]
        need(diag["ok"] and diag["shape"] and len(diag["eyes"]) == 2 and
             all(x["finite"] and x["fail"] == x["invalid"] == 0 and x["max_abs"] <= limit
                 for x in diag["eyes"]), "candidate diagnostic")
    rows = sorted((v for v in load(sub/"trace.json") if v["reason"] == "birth"), key=lambda v: v["order"])
    need(len(rows) == info["moves"] and (name != "keep" or not rows), "action count")
    geometry = check_field(k, parent, state, rows)
    for i, row in enumerate(rows, N):
        with np.load(lock/"bank"/f"{row['anchor']:03d}.npz", allow_pickle=False) as bank:
            j = row["slot"]
            need(all(bank[key][j].tobytes() == state[key][i].tobytes() for key in c.KEYS[:3])
                 and np.array_equal(bank["joint"][j], [row[t] for t in ("gain", "alpha", "gray")])
                 and int(bank["legal"].sum()) == len(bank["ds"]) and
                 bank["ds"][j] == row["d"] and bank["size"][j] == row["size"], "bank")
    near = nearby(k, state)
    need(near.tolist() == load(sub/"counterfactual.json")["near"] and
         near.sum() == info["near_old"], "old neighbour")
    cpu = arrays(sub/"cpu.npz")
    need(cpu["footprint"].shape == cpu["image"].shape == (2, *c.SHAPE) and
         cpu["footprint"].dtype == bool and np.isfinite(cpu["visibility"]).all() and
         int(c.visible(cpu["visibility"][N:]).sum()) == info["visibility"]["new_both"], "CPU view")
    need(float(abs(cpu["image"]-arrays(sub/"prediction.npz")["image"]).max()) <= 1.e-7, "canvas")
    return dict(moves=len(rows), near=int(near.sum()), shape=geometry, both=info["visibility"]["new_both"],
                footprint=cpu["footprint"].sum((1, 2)).tolist())


def copy(src, dst):
    with src.open("rb") as a, dst.open("xb") as b:
        shutil.copyfileobj(a, b)
    need(sha(src) == sha(dst), "copy")


def cpu(photo, src, lock, root):
    k, doc, old = upstream(photo, src, lock)
    base = read(src/"base.npz")
    need(c.validate(base) == N and base["born"].max() <= 120 and old_mask(k, base, base) == 31,
         "old scene")
    roles = {name: admit(k, base, lock, name, doc["roles"][name]) for name in ROLES}
    need(doc["allow_after_native_check"] == bool(roles["guard"]["moves"]), "trigger")
    for name in c.LOCKS:
        copy(src/name, root/name)
    for name in ROLES:
        target = root/"cpu"/name
        target.mkdir(parents=True)
        for file in ("state.npz", "cpu.npz", "trace.json"):
            copy(lock/name/file, target/file)
    cfg = dict(camera=vars(k), source=old["source"], photo=old["photo"], seed=c.SEED, steps=STEPS,
               loss_mask=old["loss_mask"], roles=ROLES, code=code(), candidate=PIN, selection=FIRST)
    write(root/"cpu.json", dict(config=cfg, files=files(root), arms=roles))
    print("admitted", {a: x["moves"] for a, x in roles.items()}, flush=True)


def checked(root, stage, exact=False):
    path = root/(stage+".json")
    doc = load(path)
    if stage == "cpu":
        need(doc["config"]["code"] == code(), "code")
    else:
        need(doc["cpu"] == sha(root/"cpu.json") and doc["files"]["cpu.json"] == doc["cpu"], "cpu")
    need(all(sha(root/file) == val for file, val in doc["files"].items()), "stage "+stage)
    if exact:
        need(set(files(root)) == set(doc["files"]) | {path.name}, "stage inventory")
    return doc


def state_paths(root, name):
    return [root/"cpu"/name/"state.npz", root/"ready"/(name+".npz")]+[
        root/name/("init"+key+".npz") for key in ("", "_reload", "_view", "_right",
                                                  "_native_view", "_native_right")]


def equivalent(root):
    out = {}
    for name in ROLES:
        current = state_paths(root, name)
        same = (other for other in out if out[other] == other and
                all(equal(arrays(a), arrays(b)) for a, b in
                    zip(current, state_paths(root, other), strict=True)))
        out[name] = next(same, name)
    return out


def schedule(eq, moved):
    first = {"keep": "keepA"}
    mapping = {"keepA": "keepA", "keepB": "keepB"}
    for name in ORDER[2:]:
        mapping[name] = first.setdefault(eq[name], name)
    jobs = list(dict.fromkeys(mapping.values()))
    orders = []
    if moved:
        for b in range(BLOCKS):
            order = jobs.copy()
            random.Random(78100+b).shuffle(order)
            orders.append(order)
    return mapping, orders


def origin(job):
    return "keep" if job in ("keepA", "keepB") else job
