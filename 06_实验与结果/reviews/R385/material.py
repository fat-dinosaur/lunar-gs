"""E077 无参考部分。检查完整字节链，逐臂重建冻结动作并独立全幅验证。"""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
EXP = REV.parent
ROOT = EXP.parent
REC = EXP/"records"
SRC = ROOT/"05_算法代码/ellipsoid_gs"
SEAL = "58a08d999a62891ead75f87f0896cdbe80b91279600ff7098835de94e78d53cb"
CPU = "9b3eb696539be08accfec54448efc801b4c03d4b8bf09db274a754438b4dac11"
READY = "8da5f9d0f3dd331f57a4e7cf318989d6a48ebf14088d9929c25294959108ba20"
PREV = "4eb2b8025d7311399e59fa8e934b167389b05387454c4903c7a5c68cd6285e4e"
PHOTO = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
FAMILIES = ("plane", "thin")
POLICIES = ("legacy", "local3", "stable", "joint")
ALL = ("keep", "volume", "window", *(a+"_"+p for a in FAMILIES for p in POLICIES))
TRAIN = ("keepA", "keepB", "plane_joint", "plane_stable", "thin_joint", "thin_stable")
N = 13580
sys.path.insert(0, str(SRC))


def need(test, message):
    if not test:
        raise ValueError(message)


def eq(x, y, why):
    need(np.array_equal(x, y), why)


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(**fields):
    buf = io.BytesIO()
    np.savez(buf, **fields)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def arrays(p, keys=None):
    with np.load(p, allow_pickle=False) as f:
        need(len(set(f.files)) == len(f.files), "duplicate keys")
        return {k: f[k] for k in (f.files if keys is None else keys)}


def count(x):
    return int(np.count_nonzero(x))


def same(a, b):
    return set(a) == set(b) and all(v.dtype == b[k].dtype and np.array_equal(v, b[k])
                                   for k, v in a.items())


def save(out, name, do_save):
    path = HERE/name
    if do_save:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1)
            f.write("\n")
    else:
        need(load(path) == out, "replay "+name)


def sealed(run, prev, image):
    for folder, name, h in ((REC/"E077", "predictions.json", SEAL),
                            (REV/"R383", "ready.json", READY), (REV/"R383", "cpu.json", CPU)):
        need(sha(folder/name) == sha(run/name) == h, name)
    main, ready, cpu = (load(run/file) for file in ("predictions.json", "ready.json", "cpu.json"))
    cfg, files = main["config"], main["files"]
    need(sha(REC/"E076/predictions.json") == sha(prev/"predictions.json") == PREV, "E076")
    old = load(REC/"E076/predictions.json")
    need(set(files) == {f.relative_to(run).as_posix() for f in run.rglob("*")
                        if f.is_file() and f != run/"predictions.json"}, "inventory")
    need(len(files) == 1081 and len(cfg["code"]) == 33, "inventory sizes")
    for name, h in cfg["code"].items():
        need(sha(ROOT/name) == h, "code "+name)
    for name, h in files.items():
        need(sha(run/name) == h, "sealed "+name)
    need(cpu["config"] == cfg and not cpu["failed"] and ready["config_cpu"] == CPU and
         files["ready.json"] == READY and files["cpu.json"] == CPU, "stage chain")
    for stage in (cpu, ready):
        need(all(files[p] == h for p, h in stage["files"].items()), "nested pin")
    need(cfg["photo"] == sha(image) == PHOTO and list(ALL) == cfg["roles"]
         and cfg["gate"] == .5 and cfg["eps"] == 1e-10 and cfg["budget"] == 4096
         and cfg["seed"] == ready["seed"] == 62 and cfg["steps"] == ready["steps"] == 30,
         "contract")
    known = load(REV/"R380/inputs.json")
    need({**known, **cfg["source"]} == cfg["e076"], "E076 allowlist")
    for name, h in cfg["e076"].items():
        need(old["files"][name] == h == sha(prev/name), "previous "+name)
    e73 = load(REC/"E073/predictions.json")["files"]
    for k, v in (("base", "adaptive/final"), ("base_view", "adaptive/final_view"),
                 ("base_right", "adaptive/final_right"), ("camera", "settings")):
        ext = ".json" if k == "camera" else ".npz"
        need(e73["zer/"+v+ext] == files[k+ext] == cfg["source"][k+ext], "zer "+k)
    need(all(old["config"][k] == cfg[k] for k in ("camera", "seed", "mask", "loss_mask",
                                                  "backend", "photo")), "parent config")
    need(sha(REV/"R380/results.json") == cfg["r380"]["results.json"], "R380")
    return main, ready, cpu


def visible(k, state):
    import recenter76
    return np.column_stack([eye["visibility"] for eye in recenter76.views(k, state)])


def losses(before, now, moved):
    need(before.shape == now.shape == (len(moved), 2) and np.isfinite(now).all()
         and now.min() >= 0 and now.max() <= 1+1e-12, "visibility")
    valid, good = (before >= .5).all(1), (now >= .5).all(1)
    static = valid & ~moved
    left, right = (now < .5).T
    return dict(previous=count(valid), current=count(good), lost_all=count(valid & ~good),
                old_static=count(static), lost=count(static & ~good),
                lost_l=count(static & left), lost_r=count(static & right),
                lost_lr=count(static & left & right), gained=count(good & ~valid),
                moved=count(moved), moved_bad=count(moved & ~good),
                moved_min=float(now[moved].min()) if moved.any() else None)


def weak(incoming):
    """由所有入边做并查集，不能从第三轮活跃图重新划分。"""
    root = np.arange(len(incoming))
    def find(j):
        while root[j] != j:
            j = root[j]
        return j
    for i, row in enumerate(incoming):
        for j in row:
            root[find(i)] = find(j)
    return np.array([find(k) for k in range(len(incoming))], dtype=int)


def rollback(order, candidates, components, evaluate):
    active = candidates.copy()
    removed, cascade = np.zeros_like(active), np.zeros_like(active)
    history = []
    local, legacy = None, None
    while active.any():
        v = evaluate(active)
        failures = (v < .5) & active[:, None]
        failed = failures.any(1)
        history.append([count(active), count(failed), count(failures[:, 0]),
                        count(failures[:, 1]), count(failures.all(1))])
        if not failed.any():
            break
        active &= ~failed
        if len(history) <= 3:
            removed |= failed
        if len(history) == 3:
            cascade = active.copy()
            legacy = np.zeros_like(active)
            local = active.copy()
            local[order[np.isin(components, components[failed[order]])]] = False
    if legacy is None:
        legacy, local = active.copy(), active.copy()
    return dict(legacy=legacy, local3=local, stable=active), removed, cascade, history


def exhaust(selector, selected, stats):
    _, _, _, groups = selector.reduce()
    num, trials = 0, 0
    for group, search in zip(groups, stats["search"], strict=True):
        if len(group) > 12:
            continue
        opt = -1
        test = selected.copy()
        for bits in itertools.product([False, True], repeat=len(group)):
            test[group] = bits
            trials += 1
            if (selector.values(test, group[test[group]]) >= .5).all():
                opt = max(opt, sum(bits))
        need(opt == search[2] == search[3], "small optimum")
        num += 1
    return dict(components=num, assignments=trials)


def one(run, prev, name, rig, src, before, pins, author):
    import train76_core as c
    from visibility77 import Selector
    folder = prev/"cpu"/name
    frozen = arrays(folder/"decision.npz", ["proposed", "reason", "delta"])
    why = frozen["reason"]
    mask = np.isin(why, ("move", "post_occluded", "cascade"))
    step = np.where(mask, frozen["proposed"], 0.)
    need(np.array_equal(step != 0, mask) and np.all(before[mask] >= .5)
         and np.isin(step, np.arange(-3.5, 4., .5)).all(), "candidate")
    order = np.flatnonzero(mask)
    order = order[np.argsort(src["id"][order])]
    selector = Selector(rig, src, step)
    eq(order, selector.idx, "row index")
    cache = {}
    def test(active):
        sig = np.packbits(active).tobytes()
        if sig not in cache:
            state = c.rc.transport(rig, src, step*active)
            cache[sig] = visible(rig, state)
        return cache[sig]

    own, bad, cascade, history = rollback(order, mask, weak(selector.incoming), test)
    eq(bad, why == "post_occluded", "rounds")
    eq(cascade, why == "cascade", "cascade")
    eq(own["legacy"]*step, frozen["delta"], "legacy")
    solved, _, stats = selector.solve(4096)
    for policy, selection in own.items():
        eq(selection[order], solved[policy], "direct "+policy)
    joint = np.zeros_like(mask)
    joint[order] = solved["joint"]
    own["joint"] = joint
    enumeration = exhaust(selector, solved["joint"], stats)
    info = {}
    masks, shares = {}, {}
    for policy in POLICIES:
        take = own[policy]
        d = np.where(take, step, 0.)
        state = c.rc.transport(rig, src, d)
        v = test(take)
        need(np.all(v[take] >= .5), "infeasible "+policy)
        masks[policy] = take[order]
        shares[policy+"_share"] = v
        gap = float(abs(selector.values(masks[policy])-v[order[take[order]]]).max(initial=0.))
        need(gap <= 1e-10, "selector vs renderer")
        if policy == "legacy":
            prev_vis = arrays(folder/"visibility.npz", ["before", "after"])
            eq(before, prev_vis["before"], "old seen")
            eq(v, prev_vis["after"], "old replay")
            need(same(state, arrays(folder/"state.npz")), "previous field")
        role = name+"_"+policy if name in FAMILIES else name
        if name in FAMILIES or (role in ALL and policy == "legacy"):
            base = run/"cpu"/role
            move = arrays(base/"decision.npz")
            for k, val in (("delta", d), ("proposed", step), ("reason", why)):
                eq(val, move[k], "decision "+k)
            new = arrays(base/"state.npz")
            need(same(state, new), "actual field")
            recorded = arrays(base/"visibility.npz")
            eq(before, recorded["before"], "before CPU")
            eq(v, recorded["after"], "visibility CPU")
            physical = c.movement(rig, src, new, d)
            need(physical["moved"] == count(take), "genuine motion")
            for s, orig in zip(c.bounds(c.rc.project(rig, new)[0], np.log(new["scale"].astype(float))),
                               c.bounds(c.rc.project(rig, src)[0], np.log(src["scale"].astype(float)))):
                need(not np.any(s & (~orig | take)), "new physical violation")
        h = pack(**state)
        info[policy] = dict(**losses(before, v, take), matrix_error=gap, field_sha=h)
    proof = pack(index=order, proposed=step, **masks, **shares)
    # 直到独立判决生成后才与公开选择和全量证明散列核对。
    need(proof == pins[name+"/proof.npz"] == author["proof_sha256"], name+" proof")
    for policy, v in info.items():
        ref = author["results"][policy]
        need(v["moved"] == ref["moves"] and v["field_sha"] == ref["sha256"]
             and v["lost"] == ref["lost"], "output checksum")
        if name in FAMILIES:
            need(pins[name+"/"+policy+".npz"] == v["field_sha"], "field hash")
    t = author["table"]
    need(all(stats[k] == t[k] for k in ("candidates", "edges", "upper", "bound_waves",
                                         "nonzeros", "guaranteed", "fallbacks")), "selection")
    need(t["recheck"] == enumeration, "small sets")
    return dict(proof=proof, proposals=len(order), rounds=history, cascade=count(cascade),
                bounds=stats["upper"], nodes=sum(r[1] for r in stats["search"]),
                open=sum(r[2] < r[3] for r in stats["search"]), enum=enumeration,
                added=count(joint & ~own["stable"]), removed=count(~joint & own["stable"]),
                actual_renders=len(cache), results=info)


def inspect(run, prev, image):
    doc, _, _ = sealed(run, prev, image)
    cfg = doc["config"]
    import train76_core as c
    rig = c.Rig(**cfg["camera"])
    _, mask, good = c.photos(image, rig, PHOTO)
    eq(mask.sum((1, 2)), cfg["mask"], "valid pixels")
    eq(good.sum((1, 2)), cfg["loss_mask"], "training region")
    src = c.read(run/"base.npz")
    need(c.validate(src) == N, "count")
    before = visible(rig, src)
    results = load(REV/"R380/results.json")
    report = {}
    for name in ("plane", "thin", "keep", "volume", "window", "sheet", "image"):
        report[name] = one(run, prev, name, rig, src, before, cfg["r380"], results["arms"][name])
        print(name, "verified", report[name]["proposals"], report[name]["added"], flush=True)
    return dict(seal=SEAL, files=len(doc["files"]), sources=len(cfg["code"]), arms=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "previous", "photo"):
        p.add_argument(k, type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    save(inspect(a.run, a.previous, a.photo), "material.json", a.save)
