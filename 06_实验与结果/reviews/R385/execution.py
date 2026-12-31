"""R385 检查第零步与八个训练区组。独立于评分，不读几何参考。"""
import argparse
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from material import (ALL, TRAIN, FAMILIES, READY, SEAL, N, REV, arrays, count,
                      eq, load, losses, need, same, save, sealed, sha, visible)


def origin(name):
    return "keep" if name in ("keepA", "keepB") else name


def plan(equivalent, moves):
    roots, route = {"keep": "keepA"}, {}
    if not moves:
        return route, []
    for name in TRAIN:
        route[name] = name if origin(name) == "keep" else roots.setdefault(equivalent[name], name)
    runs = [r for r in TRAIN if route[r] == r]
    if len(runs) == 2:
        return {}, []
    draws = []
    for b in range(8):
        copy = runs[:]
        random.Random(77100+b).shuffle(copy)
        draws.append(copy)
    return route, draws


def equivalence(run):
    def payload(key):
        return [run/"cpu"/key/"state.npz", run/"ready"/(key+".npz")]+[
            run/key/("init"+x+".npz") for x in ("", "_reload", "_view", "_right",
                                                 "_native_view", "_native_right")]
    classes = {}
    for key in ALL:
        for ref in tuple(dict.fromkeys(classes.values())):
            if all(same(arrays(p), arrays(q)) for p, q in zip(payload(key), payload(ref), strict=True)):
                classes[key] = ref
                break
        else:
            classes[key] = key
    return classes


def effect(ref, view):
    def ok(x):
        return (x["z"] > 0) & (x["alpha"] > 0) & (x["alpha"] <= 1)
    old, new = ok(ref), ok(view)
    both = old & new
    delta = abs(view["z"][both].astype(float)-ref["z"][both])*1000
    return dict(both=count(both), changed=count(delta > .1), mean_mm=float(delta.mean()),
                max_mm=float(delta.max()), lost=count(old & ~new), added=count(new & ~old))


def marks(a, b):
    return dict(both=a["both"], above_0_1_mm=a["changed"], before_only=a["lost"],
                after_only=a["added"]) == {k:b[k] for k in ("both", "above_0_1_mm",
                                                             "before_only", "after_only")}


def original(k, field):
    # 物方细微再编码与训练中的原生界不同，按两种坐标都记。
    d = k.fx*k.base/field["xyz"][:, 2].astype(float)
    s = np.log(field["scale"].astype(float))
    return np.column_stack([(d < 48) | (d > 396), ((s < -11) | (s > -1.5)).any(1)])


def verify_checkpoint(root, stem, stats, k, base, d, old, image, masks, template, visibility_cache):
    import train76_core as c
    f = lambda suffix: root/(stem+suffix+".npz")
    state, reload = arrays(f("")), arrays(f("_reload"))
    projection = arrays(f("_project"))
    actual, shape = c.geometry(k, state)
    need(same(projection, actual) and stats["shape"] == shape, "stored projection")
    covariance, _ = c.geometry(k, reload)
    result = dict(min_variance=shape["min_variance_m2"],
                  min_reload_variance=float(np.linalg.eigvalsh(covariance["cov"]).min()))
    x0 = original(k, base)
    for tag, v in (("export", state), ("reload", reload)):
        for key in ("id", "parent", "born"):
            eq(v[key], base[key], "fixed topology")
        candidate = original(k, v)
        result[tag+"_outside"] = candidate.sum(0).tolist()
        result[tag+"_moved_outside"] = candidate[d != 0].sum(0).tolist()
        result[tag+"_new"] = (candidate & ~x0).sum(0).tolist()
        if stem == "init":
            need(not candidate[d != 0].any() and not (candidate & ~x0).any(), "new start clipping")
        sig = sha(f("" if tag == "export" else "_reload"))
        if sig not in visibility_cache:
            visibility_cache[sig] = visible(k, v)
        measured = visibility_cache[sig]
        eq(measured, arrays(f("_visibility"), [tag])[tag], tag+" visibility")
        status = losses(old, measured, d != 0)
        if stem == "init":
            need(not status["moved_bad"], "hidden moved kernel")
        result[tag] = status
    photo = []
    for i, side in enumerate(("_view", "_right")):
        before, after = arrays(f("_native"+side)), arrays(f(side))
        dif = effect(before, after)
        need(marks(dif, stats["reload"][i]), "readout")
        target, on = image[i], masks[i]
        mse = float(np.square(after["image"][on].astype(float)-target[on]).mean())
        published = stats["photo"][i]
        need(abs(mse-published["mse"]) < 1e-12 and count(on) == published["n"]
             and count(after["alpha"][on] >= .5) == published["coverage"], "photometry")
        photo.append(float(np.square(before["image"][on].astype(float)-target[on]).mean()))
        result["LR"[i]] = dict(reload=dif, relative_keep=effect(template[i], after),
                               image_mse=mse, half=count(after["alpha"][on] >= .5))
    result["native_mse"] = .5*sum(photo)
    return result


def inspect(run, prev, photo):
    main, ready, cpu = sealed(run, prev, photo)
    cfg = main["config"]
    need(sha(REV/"R383/audit.py") == "dff6c7c4ab6cde7a20c9df7ad0b074ecf0d42f08254123b84d31995b1abd8c1b",
         "R383 source")
    sys.path.insert(0, str(REV/"R383"))
    import audit as independent
    import train76_core as c
    k = c.Rig(**cfg["camera"])
    images, _, masks = c.photos(photo, k, cfg["photo"])
    old_state = c.read(run/"base.npz")
    before = visible(k, old_state)
    old = arrays(run/"parent.npz")
    expected = equivalence(run)
    steps = {a:arrays(run/"cpu"/a/"decision.npz", ["delta"])["delta"] for a in ALL}
    route, orders = plan(expected, count(steps["plane_joint"]))
    need(orders and len(orders) == 8 and len(main["blocks"]) == 8, "stopped or incomplete")
    for obj in (main, ready):
        need(not obj["stopped"] and expected == obj["equivalent"] and route == obj["mapping"]
             and orders == obj["orders"], "schedule drift")
    need(expected["plane_legacy"] == expected["thin_legacy"] == "keep", "legacy")
    need(same(old, arrays(run/"ready/keep.npz")), "original restart")
    # 独立的 CPU 验收器直接读取本批原件。另核所有导出和重载状态的真实双眼份额、投影与照片。
    au = independent.audit(run)
    need(au["executions"] == sum(map(len, orders)) and au["keep_executions"] == 16
         and au["equivalent"] == expected and au["mapping"] == route, "audit")
    cache = {}
    result = dict(seal=SEAL, equivalent=expected, mapping=route, orders=orders, ready=READY,
                  first={}, runs={}, adam_last_max=au["last_adam_max_abs"],
                  same_trace=au["equal_trace_files"])
    def template(role, phase):
        return [arrays(run/role/(phase+tag+".npz")) for tag in ("_view", "_right")]
    keep = template("keep", "init")
    source = [arrays(run/("base"+s+".npz")) for s in ("_view", "_right")]
    for name in ALL:
        stats = load(run/name/"init.json")
        need(stats["seed"] == 62 and stats["empty"] and stats["shape"]["min_variance_m2"] > 0,
             "init marker")
        v = arrays(run/"ready"/(name+".npz"))
        d = steps[name]
        eq(v["p"][:, 2], old["p"][:, 2]+d.astype(np.float32), "pretraining disparity")
        for field in ("q", "s", "a", "c", "p"):
            eq(v[field][d == 0], old[field][d == 0], "old kernels")
        detail = verify_checkpoint(run/name, "init", stats, k, old_state, d, before, images, masks,
                                   keep, cache)
        info = main["initial"][name]
        need(info["equivalent"] == expected[name] and info["moved"] == count(d), "initial claim")
        for i, frame in enumerate(template(name, "init")):
            rel = detail["LR"[i]]["relative_keep"]
            need(marks(rel, info["relative_keep"][i]) and
                 marks(effect(source[i], frame), info["relative_base"][i]), "base effect")
        result["first"][name] = detail
        print("init", name, flush=True)
    p = count(steps["plane_joint"])
    gate = dict(plane100=p >= 100, changed=result["first"]["plane_joint"]["L"]["relative_keep"]["changed"],
                selection={f:count(steps[f+"_joint"]) > count(steps[f+"_stable"])
                           and expected[f+"_joint"] != expected[f+"_stable"] for f in FAMILIES})
    need(gate == main["action"], "action")
    result["action"] = gate
    last, block_hash = 0, None
    for block, order in enumerate(orders):
        prefix = "b"+str(block)
        bfile = run/(prefix+".json")
        meta = load(bfile)
        need(meta["order"] == order and meta["previous"] == block_hash
             and meta["ready"] == READY, "block chain")
        block_hash = sha(bfile)
        published = main["blocks"][block]
        need(published["block_sha256"] == block_hash and published["order"] == order, "block")
        prior = []
        same_block = template(prefix+"_keepA", "final")
        for rank, role in enumerate(order):
            name = prefix+"_"+role
            src = origin(role)
            folder = run/name
            history = load(folder/"trained.json")
            marker = load(folder/"clock.json")
            elapsed = meta["times_ns"][rank]
            sig = sha(folder/"trained.json")
            need(last < elapsed[0] < elapsed[1] and marker == dict(ns=elapsed, block=block, role=role,
                 prior=prior, sha=sig) and sig == meta["trained"][role], "order")
            last = elapsed[1]
            prior.append(sig)
            start = arrays(run/"ready"/(src+".npz"))
            need(same(start, arrays(run/"ready"/(name+".npz"))) and history["ready"] == READY,
                 "fresh input")
            trace = arrays(folder/"trace.npz")
            eq(trace["step"], np.arange(31), "step index")
            end = arrays(folder/"end.npz")
            adam = arrays(folder/"history.npz")
            any_step = np.zeros(30, bool)
            for field in ("q", "s", "a", "c", "p"):
                t = trace[field]
                eq(start[field], t[0], "state 0")
                eq(t[-1], end[field], "state 30")
                any_step |= (t[1:] != t[:-1]).any((1, 2))
                need(np.isfinite(t).all() and adam[field+"_step"].item() == 30, "updates")
            need(any_step.all(), "unchanged step")
            # 未作 CUDA 反传重算，只核初始光度与记录链能支持的必要条件。
            gap = abs(float(trace["loss"][0])-result["first"][src]["native_mse"])
            need(gap < 1e-8, "starting loss")
            stats = load(folder/"stats.json")
            need(stats["seed"] == 62 and not stats["changes"] and len(stats["trace"]) == 30
                 and published["stats"][role]["train_seconds"] == stats["training_and_io_seconds"],
                 "trajectory")
            detail = verify_checkpoint(folder, "final", stats["phases"]["final"], k, old_state,
                                       steps[src], before, images, masks, same_block, cache)
            original = arrays(run/src/"init_visibility.npz", ["export"])["export"]
            after = arrays(folder/"final_visibility.npz", ["export"])["export"]
            detail.update(position=rank+1, first=float(trace["loss"][0]), last=float(trace["loss"][-1]),
                          start_loss_gap=gap, seconds=stats["training_and_io_seconds"],
                          from_init=losses(original, after, steps[src] != 0))
            need(detail["from_init"]["lost"] == published["stats"][role]["from_init"]["lost"]
                 and all(detail[a]["lost"] == published["stats"][role]["visibility"][a]["lost"]
                         for a in ("export", "reload")), "loss accounting")
            result["runs"][name] = detail
            del trace, adam
            print(name, "verified", flush=True)
    result.update(rendered_fields=len(cache), physical_runs=len(result["runs"]))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "previous", "photo"):
        p.add_argument(k, type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    save(inspect(a.run, a.previous, a.photo), "execution.json", a.save)
