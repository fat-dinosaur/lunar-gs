"""Geometry of frozen R403 answers. Surface, slot and CPU readings never substitute for each other."""
from pathlib import Path
import sys
import hashlib
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock405 import (np, HERE, PUB, FB, BASE, JOBS, ROLES, memory, read, require, save, lf, origin, work)
from audit405 import predictions
from score402 import open_reference, summary, transition, joint, diff, export

LOCKED = ("PLAN.md", "lock405.py", "audit405.py", "seal.json", "audit.json",
          "score405.py", "verify405.py", "checks405.py", "independent/pre.json", "independent/verify.py")
MAIN = ("group", "freeze", "gray", "mean", "double")
OLD = "old"
RELEASE = HERE/"release.json"
Q = (("formation", ("classic", "group", "z0.classic", "z0.group")),
     ("train0", ("z0.classic", "z0.group", "b0.classic", "b0.group")),
     ("train1", ("z0.classic", "z0.group", "b1.classic", "b1.group")),
     ("mix", ("b0.double", "b0.mix", "b1.double", "b1.mix")))


def alt(name, secondary=False):
    m, step = name.split(".")
    if step == "center":
        return m
    return ("z0" if step == "zero" else step)+"."+m+(".loose" if secondary else "")


def permit():
    r = read(RELEASE)
    require(r["allow"] is True and r["locked"] == {k: lf(HERE/k) for k in LOCKED}, "release")


def prepare(root, event, replay):
    seal, audit, trace, z, raw, domains = predictions(root, event, replay)
    require(seal == read(HERE/"seal.json") and audit == read(HERE/"audit.json")["fields"], "seal")
    if replay:
        require(trace == read(HERE/"audit.json")["trajectories"], "trajectory replay")
    independent = read(HERE/"independent/pre.json")
    require(independent["code"] == lf(HERE/"independent/verify.py") and
            independent["plan"] == lf(HERE/"PLAN.md") and len(independent["answers"]) == 44, "counter")
    for key, both in independent["answers"].items():
        for secondary, values in enumerate(both):
            x = z[alt(key, secondary)]
            require([int(np.isfinite(x).sum()), hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()]
                    == values, "predictions disagree "+key)
    return z, raw, domains


def strong(arm, baseline):
    gap = min(arm)-max(baseline)
    span = max(max(arm)-min(arm), max(baseline)-min(baseline))
    return dict(margin=gap, required_over=span, win=gap > span)


def decision(idx, loose):
    def at(key, kind="points", region="H"):
        return idx[kind, alt(key, loose), region]

    def passes(key):
        return at(key)["ok10"]

    def both(method):
        return [passes(method+".b"+str(b)) for b in (0, 1)]

    trials = {}
    for method in JOBS:
        x = both(method)
        fixed = [origin(method)+tag for tag in (".center", ".zero")]
        trials[method] = dict(H=x, gap=abs(x[1]-x[0]), both_up=min(x) > max(map(passes, fixed)),
                              versus={k: strong(x, [passes(k)]) for k in fixed})
    wins = {k: strong(both("mix"), both(k)) for k in MAIN}
    wins.update(trials["mix"]["versus"])
    guard = {}
    for b in ("mix.b0", "mix.b1"):
        for a in ("group.zero", "double.b0", "double.b1"):
            delta = {}
            for kind, keys in (("points", ("all", "O", "H")), ("x4", ("all", "OO", "HH", "contrast"))):
                for k in keys:
                    name = k if kind == "points" else "x4_"+("high" if k == "contrast" else k)
                    delta[name] = at(b, kind, k)["cap100"]-at(a, kind, k)["cap100"]
            delta["O_lost"] = at(b, region="O")["old_loss"]-at(a, region="O")["old_loss"]
            guard[a+"/"+b] = dict(delta=delta, passed=max(delta.values()) <= 0)
    ok = all(t["win"] for t in wins.values())
    protected = all(t["passed"] for t in guard.values())
    return dict(trials=trials, mix=dict(wins=wins, guard=guard, strong=ok, protected=protected,
                passes=ok and protected, complete_O=not any(at(k, region="O")["old_loss"]
                                                            for k in ("mix.b0", "mix.b1"))),
                group_vs={k: strong(both("group"), both(k)) for k in ("row", "classic", "pin", "photo", "free")})


def flow_keys():
    # Capture only difference channels specified before access. All sheets retain every method.
    fixed = [(r, "z0."+r) for r in ROLES]
    fixed += [("cpu."+r, "z0."+r) for r in ROLES]
    fixed += [(r, "group") for r in ("classic", "row", "free", "no_anchor")]
    fixed += [("z0."+r, "z0.group") for r in ("classic", "row", "pin", "free", "no_anchor", "photo")]
    for method in JOBS:
        r = origin(method)
        for b in ("b0.", "b1."):
            fixed += [(r, b+method), ("z0."+r, b+method)]
        fixed.append(("b0."+method, "b1."+method))
    for b in ("b0.", "b1."):
        fixed += [(b+m, b+"mix") for m in MAIN]+[(b+m, b+"group") for m in BASE[1:]]
        fixed += [("z0.no_anchor", b+"group"), ("z0.no_anchor", b+"mix"),
                  ("z0.free", b+"mix"), (b+"pin", b+"mix"), (b+"free", b+"mix")]
    fixed += [("b0.double", "b1.mix"), ("b1.double", "b0.mix")]
    loose = lambda k: k if k in ROLES else k+".loose"
    return list(dict.fromkeys(fixed+[(loose(a), loose(b)) for a, b in fixed]))


def records(d, z, raw, domains):
    truth = FB/(d+DELTA)
    correct = domains[0]["O"] & (abs(z[OLD]-truth) <= 10)
    require(int(correct.sum()) == 31995, "legacy old correct")
    data, idx = {}, {}
    for kind, masks in zip(("points", "x4", "y1"), domains, strict=True):
        target = diff(truth, kind)
        planes = {k: diff(a, kind) for k, a in z.items()}
        data[kind] = []
        for key, val in planes.items():
            for g, m in masks.items():
                line = summary(val, target, m, d if kind == "points" else None, raw.get(key))
                if kind == "points":
                    prior = correct & m
                    line.update(old_ok=int(prior.sum()), old_loss=int((prior & ~(abs(val-target) <= 10)).sum()),
                                old_missing=int((prior & ~np.isfinite(val)).sum()))
                idx[kind, key, g] = line
                data[kind].append(dict(method=key, group=g, **line))
        joint_rows = data.setdefault("joint", [])
        for label, keys in Q:
            for suffix in ("", ".loose"):
                ids = tuple(k if k in ROLES else k+suffix for k in keys)
                for g, m in masks.items():
                    counts = joint(planes, target, m, ids)
                    require(sum(counts.values()) == idx[kind, keys[0], g]["ref"], "joint size")
                    for i, k in enumerate(ids):
                        require(sum(n for code, n in counts.items() if code[i] == "2")
                                == idx[kind, k, g]["ok10"], "joint pass")
                    joint_rows.extend(dict(kind=kind, comparison=label, gate="loose" if suffix else "half",
                                           group=g, status=code, n=n) for code, n in counts.items())
        allpairs = data[kind+"_pairs"] = []
        for a, b in flow_keys():
            for g, m in masks.items():
                if kind == "points" and g not in ("all", "H", "O", "nearH", "farH", "accept", "change",
                                                   "fallback", "contrast"):
                    continue
                pair = transition(planes[a], planes[b], target, m)
                r, s = idx[kind, a, g], idx[kind, b, g]
                require(pair["common"]+pair["drop"] == r["both"] and
                        pair["common"]+pair["add"] == s["both"] and
                        pair["net"] == s["ok10"]-r["ok10"], "pair")
                if kind != "points":
                    def lost(v):
                        return np.where(~np.isfinite(v), 0, np.where(v*target <= 0, 1, 2))
                    test = m & np.isfinite(target) & (abs(target) > 10)
                    cat = 3*lost(planes[a])[test]+lost(planes[b])[test]
                    hist = np.bincount(cat, minlength=9)
                    pair.update({f"sign{i//3}{i%3}": int(x) for i, x in enumerate(hist)})
                allpairs.append(dict(before=a, after=b, group=g, **pair))
        print("assembled", kind, len(data[kind]), len(allpairs), memory(), flush=True)
        del planes
    return data, {tag: decision(idx, tag == "secondary") for tag in ("main", "secondary")}


def run(root, out, event):
    permit()
    z, raw, domains = prepare(root, event, False)
    event.update(gate="left_core")
    d = open_reference(root, domains[0]["O"])
    event.update(gate="statistics")
    tables, verdict = records(d, z, raw, domains)
    folder = out/"tables"
    folder.mkdir()
    for name, rows in tables.items():
        with (folder/(name+".csv")).open("xb") as f:
            f.write(export(rows))
    save(folder/"decision.json", verdict)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("score405.py ROOT")
    work(Path(sys.argv[1]), "score", run)
