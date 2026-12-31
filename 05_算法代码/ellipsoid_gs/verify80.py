"""R392 无标签独立复读。使用 E077 的 CPU 解码、末步和轨迹检查，不触碰外部参考。"""
from pathlib import Path
import sys
import random

import train80_core as u
from train80_core import c, read, need, arrays, sha, load, files, write, ROLES, N
import numpy as np

sys.path.insert(0, str(u.HOME.parent/"R383"))
import audit as independent


def plan_check(r, eq, moves):
    need(r["equivalent"] == eq and r["seed"] == 62 and r["steps"] == 30 and
         r["guard_moves"] == moves and r["stopped"] == (not moves), "ready roles")
    queue = ["keepA", "keepB"]
    mapping = {i: i for i in queue}
    for name in ("guard", "ncc", "joint", "flat", "front", "color", "ncc_raw"):
        hits = [p for p in queue if eq["keep" if p.startswith("keep") else p] == eq[name]]
        if not hits:
            queue.append(name)
        mapping[name] = hits[0] if hits else name
    expected = []
    if moves:
        for seed in range(78100, 78108):
            trial = list(queue)
            random.Random(seed).shuffle(trial)
            expected.append(trial)
    need(r["orders"] == expected and r["mapping"] == mapping, "draw or alias")


def channels(root, prefix):
    return [arrays(root/(prefix+side+".npz")) for side in u.SIDES]


def compare(x, y):
    def one(a, b):
        def valid(frame):
            return (frame["z"] > 0) & (frame["alpha"] > 0) & (frame["alpha"] <= 1.)
        old, new = valid(a), valid(b)
        both = old & new
        z = 1000.*np.abs(a["z"][both].astype(float)-b["z"][both])
        return dict(common=len(z), lost=int((old & ~new).sum()), gained=int((~old & new).sum()),
                    missing=int((~new).sum()), above_0_1_mm=int((z > .1).sum()),
                    mean_mm=float(z.mean()), max_mm=float(z.max()),
                    mean_gray=float(abs(a["image"].astype(float)-b["image"]).mean()))
    return [one(a, b) for a, b in zip(x, y, strict=True)]


def mass(folder, phase, source, k):
    w = arrays(folder/(phase+"_weights.npz"))
    state = read(folder/(phase+"_reload.npz"))
    n = len(state["id"])
    need(all(np.isfinite(a).all() for a in w.values()), "weight finite")
    need(np.array_equal(w["id"], state["id"][N:]) and
         np.array_equal(w["near"], u.nearby(k, state)), "weight identity")
    need(w["mass"].shape == w["fit"].shape == (n, 2) and
         w["direct"].shape == w["isolated"].shape == (n-N, 2), "weight shape")
    for t, v in (("mass", "direct"), ("fit", "train")):
        need(np.allclose(w[t][N:], w[v], atol=1.e-6, rtol=5.e-5)
             and np.array_equal(w[t][N:] > 0, w[v] > 0), "indicator")
    for i, eye in enumerate(channels(folder, phase)):
        total = eye["alpha"].sum(dtype=float)
        need(abs(w["mass"][:, i].sum()-total) < 1.e-5*max(1., total), "alpha")
    need(np.allclose(w["share"]*w["isolated"], w["direct"], atol=1.e-10, rtol=1.e-12)
         and (w["share"] <= 1.0001).all() and (w["share"] >= 0).all(), "fraction")
    mm = 1000.*np.linalg.norm(state["xyz"][N:].astype(float)-source["xyz"][N:], axis=1)
    need(np.allclose(mm, w["shift_mm"], atol=1.e-10, rtol=0.), "new shift")
    return w


def classes(root, assigned, role):
    for earlier in assigned:
        if assigned[earlier] != earlier:
            continue
        def keys(s):
            return [root/"cpu"/s/"state.npz", root/"ready"/(s+".npz")]+[
                root/s/("init"+k+".npz") for k in ("", "_reload", "_native_view", "_native_right",
                                                  "_view", "_right")]
        if all(independent.equal(arrays(l), arrays(r)) for l, r in zip(keys(role), keys(earlier), strict=True)):
            return earlier
    return role


def initial(root, public=True):
    cpu = u.checked(root, "cpu")
    r = u.checked(root, "ready")
    if public:
        for f in ("ready.json", "cpu.json"):
            need(sha(root/f) == sha(u.HOME/f), "stage commit")
    k = c.Rig(**cpu["config"]["camera"])
    source = read(root/"base.npz")
    old = arrays(root/"parent.npz")
    independent.field(old, N, source, True)
    eq, info = {}, {}
    for role in ROLES:
        f = root/role
        state = read(root/"cpu"/role/"state.npz")
        native = arrays(root/"ready"/(role+".npz"))
        recoded = arrays(f/"init_reencoded.npz")
        count = len(state["id"])
        extra = count-N
        need(extra == cpu["arms"][role]["moves"], "initial size")
        u.prefix(source, state)
        u.prefix(old, native)
        for data in (native, recoded):
            independent.field(data, count, state, True)
        report = load(f/"init.json")
        need(report["empty"] and report["seed"] == 62, "pristine")
        built, error = independent.checkpoint(lambda key: arrays(f/key), vars(k), state,
                                              native, "init", report)
        for suffix in ("", "_reload"):
            u.prefix(read(root/"keep"/("init"+suffix+".npz")), built[suffix])
            u.old_mask(k, source, built[suffix])
        u.prefix(arrays(root/"keep/init_reencoded.npz"), recoded)
        error = max(error, independent.decode(vars(k), recoded, built["_reload"]),
                    independent.decode(vars(k), native, state))
        w = mass(f, "init", state, k)
        v = r["roles"][role]["actual"]
        need(int((w["share"] >= .5).all(1).sum()) == v["half"] and
             int((w["direct"] > 0).all(1).sum()) == v["positive"], "readout count")
        eq[role] = classes(root, eq, role)
        pair = channels(f, "init")
        info[role] = dict(moves=extra, actual=v, max_decode_m=error,
                          keep=compare(channels(root/"keep", "init"), pair),
                          base=compare(channels(root, "base"), pair))
    plan_check(r, eq, info["guard"]["moves"])
    return r, info


def verify_run(root, k, tag, role, ready, complete):
    folder = root/tag
    source = read(root/"cpu"/role/"state.npz")
    marker = load(folder/"trained.json")
    need(marker["ready"] == sha(root/"ready.json") and marker["native"] ==
         sha(root/"ready"/(tag+".npz")) == ready["files"]["ready/"+role+".npz"], "ready chain")
    need(complete["source"] == role and complete["trained"] == sha(folder/"trained.json") and
         complete["weights"] == sha(folder/"final_weights.npz"), "completion")
    need(all(sha(folder/key) == value for key, value in marker["files"].items()), "trained files")
    for f in ("init.json", "init.npz", "init_native_view.npz", "init_native_right.npz"):
        need(marker["files"][f] == ready["files"][role+"/"+f], "restart copy")
    stats = load(folder/"stats.json")
    start = arrays(root/"ready"/(tag+".npz"))
    last = arrays(folder/"end.npz")
    independent.field(last, len(source["id"]), source, True)
    worst = independent.training(start, last, arrays(folder/"trace.npz"),
                                 arrays(folder/"history.npz"), stats, tag)
    fields, err = independent.checkpoint(lambda f: arrays(folder/f), vars(k), source, last,
                                         "final", stats["phases"]["final"])
    w = mass(folder, "final", source, k)
    need(np.isfinite(fields["_reload"]["scale"]).all(), "final axes")
    info = complete["actual"]
    need(info["positive"] == (w["direct"] > 0).all(1).sum() and
         info["half"] == (w["share"] >= .5).all(1).sum(), "contribution")
    return dict(sha=sha(folder/"complete.json"), last_update_max=worst, decode_m=err,
                seconds=stats["training_and_io_seconds"], old_lost=info["old_lost"],
                both=info["positive"], train=info["train"], half=info["half"],
                new_shift_mm=info["shift_mm"], loss=[stats["trace"][i][1] for i in (0, -1)])


def build(root, public=True):
    r, init = initial(root, public)
    cpu = load(root/"cpu.json")
    k = c.Rig(**cpu["config"]["camera"])
    previous = None
    last = 0
    blocks, hashes = [], set()
    inventory = set(r["files"]) | {"ready.json"}
    for b, order in enumerate(r["orders"]):
        name = f"b{b}"
        chain = root/(name+".json")
        doc = load(chain)
        need(doc["previous"] == previous and doc["order"] == order and
             doc["ready"] == sha(root/"ready.json") and doc["start_ns"] > last and
             set(doc["completed"]) == set(order), "block chain")
        previous, last = sha(chain), doc["start_ns"]
        inventory.add(chain.name)
        summary = {}
        for job in order:
            tag = name+"_"+job
            folder = root/tag
            complete = load(folder/"complete.json")
            need(doc["completed"][job] == sha(folder/"complete.json") and
                 last < complete["start_ns"] < complete["end_ns"], "execution order")
            last = complete["end_ns"]
            summary[job] = verify_run(root, k, tag, u.origin(job), r, complete)
            hashes.add(sha(folder/"trace.npz"))
            inventory.add("ready/"+tag+".npz")
            inventory.update(tag+"/"+f for f in [*load(folder/"trained.json")["files"],
                                                   "trained.json", "complete.json", "final_weights.npz"])
        need(last < doc["end_ns"], "last execution")
        last = doc["end_ns"]
        pair = lambda a: channels(root/(name+"_"+a), "final")
        a, g = pair("keepA"), pair(r["mapping"]["guard"])
        versus = {j: compare(pair(j), g) for j in order if j != r["mapping"]["guard"]}
        blocks.append(dict(order=order, block_sha256=previous, stats=summary,
                           within_keep=compare(a, pair("keepB")), guard_against=versus))
        print("checked", b, flush=True)
    data = files(root)
    data.pop("predictions.json", None)
    need(set(data) == inventory, "unlisted files")
    return dict(id="E080", schema="E080.predictions.v1", config=cpu["config"], files=data,
                ready=sha(root/"ready.json"), initial=init, equivalent=r["equivalent"],
                orders=r["orders"], mapping=r["mapping"], stopped=r["stopped"], blocks=blocks,
                independent_runs=sum(map(len, r["orders"])), distinct_traces=len(hashes),
                action=dict(nonempty=r["guard_moves"] > 0,
                            actual=init["guard"]["actual"]["no_near_both"],
                            changed=init["guard"]["keep"][0]["above_0_1_mm"]))


def seal(root):
    result = build(root)
    write(root/"predictions.json", result)
    print("sealed", sha(root/"predictions.json"), len(result["files"]))


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "ready":
        r, rows = initial(root, False)
        need(set(files(root)) == set(r["files"]) | {"ready.json"}, "ready inventory")
        print("ready OK", sha(root/"ready.json"), r["mapping"], sum(map(len, r["orders"])))
    elif sys.argv[1] == "all":
        need(sha(root/"predictions.json") == sha(u.PUBLIC), "prediction pin")
        need(build(root) == load(u.PUBLIC), "recomputation")
        print("verified CPU", sha(u.PUBLIC))
    else:
        raise SystemExit("ready ROOT | all ROOT")
