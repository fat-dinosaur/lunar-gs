"""Recheck only committed keys, ledger, coverage, fit residuals and leave-orbit scores (stdlib)."""
from collections import Counter, defaultdict
import json
import math
from statistics import mean

from guard import HERE, DENY, key, need, read_csv, verify_seal


def close(a, b):
    need(math.isclose(a, b, abs_tol=2e-7, rel_tol=1e-8), (a, b))


def exposure():
    raw, pool, role = set(), set(), set()
    for r in read_csv(HERE/"exposure_ranges.csv"):
        o = int(r["orbit"])
        for f in range(int(r["first"]), int(r["last"])+1):
            for target, name in [(raw, "decoded"), (pool, "coverage"), (role, "role_keys")]:
                mask = int(r[name])
                need(0 <= mask < 32, "mask")
                for s in range(1, 6):
                    if mask & (1 << (s-1)):
                        k = o, f, s
                        need(k not in target, "duplicate")
                        target.add(k)
    need(pool <= raw and role <= raw and [len(x) for x in (raw, pool, role)] == [38825, 2574, 3121], "RDR")
    cross = read_csv(HERE/"crosswalk.csv")
    centers = {key(r) for r in cross}
    swept = {key(r) for r in cross if r["old8"]}
    checked = {key(r) for r in cross if int(r["historical_fit_checked"])}
    need(centers <= pool and len(centers) == len(cross) == 135 and len(swept) == 120, "center set")
    need(sum(int(r["old_a"]) for r in cross) == 109, "legacy A")
    need(len(swept & role) == 40 and all(k[0] % 2 == 0 for k in swept & role), "old fit")
    need(not {k[:2] for k in role if k[0] in DENY} & {k[:2] for k in swept}, "locked frames")
    need(len([k for k in swept if k[0] == 10942]) == 13, "locked spots")
    for r in read_csv(HERE/"stages.csv"):
        o = int(r["orbit"])
        for name, source in [("decoded", raw), ("coverage", pool), ("role_keys", role),
                             ("exposure_in_role", role & pool), ("centers", centers),
                             ("legacy120", swept), ("strict_history", checked)]:
            need(int(r[name]) == sum(k[0] == o for k in source), name)
    return role, swept, checked


def nested(rows, fn):
    frames = defaultdict(list)
    for r in rows:
        frames[key(r)[:2]].append(fn(r))
    orbits = defaultdict(list)
    for (o, _), vals in frames.items():
        orbits[o].append(mean(vals))
    return mean(mean(v) for v in orbits.values())


def metrics(rows, fn, ref):
    close(nested(rows, fn), ref["bias"])
    close(nested(rows, lambda r: abs(fn(r))), ref["mae"])
    close(math.sqrt(nested(rows, lambda r: fn(r)**2)), ref["rmse"])
    need(len(rows) == ref["n"] and len({key(r)[:2] for r in rows}) == ref["frames"], "counts")


def check():
    verify_seal()
    role, swept, checked = exposure()
    tiles = read_csv(HERE/"sealed.csv")
    keys = {key(r) for r in tiles}
    ok = {key(r) for r in tiles if r["status"] == "ok"}
    need(len(keys) == len(tiles) == 705 and keys <= role and len(ok) == 299, "tile keys")
    need(all(o not in DENY and o % 2 == 0 for o, f, s in keys), "not fit")
    need(checked == ok & swept and len(checked) == 14, "legacy admission")
    rows = read_csv(HERE/"fit.csv")
    need([key(x) for x in rows] == [key(x) for x in tiles], "paired rows")
    for r in rows:
        if key(r) not in ok:
            need(not any(r[n] for n in ("diameter_m", "k", "disc", "center", "gauss",
                                        "east", "north", "west", "south")), "excluded values")
    result = json.loads((HERE/"summary.json").read_text("utf8"))
    for group, block in result["groups"].items():
        selected = [r for r in rows if group in ("all", r["orbit"])]
        need(Counter(r["status"] for r in selected) == block["status"], "status")
        for name, ref in block["metrics"].items():
            z = [r for r in selected if r[name]]
            metrics(z, lambda r: float(r[name]), ref)
    m = result["transfer"]
    frames = Counter(o for o, f in {key(r)[:2] for r in rows if r["disc"]})
    eligible = sorted(o for o, n in frames.items() if n >= 10)
    need(eligible == m["eligible"], "track gate")
    valid = [r for r in rows if r["disc"] and key(r)[0] in eligible]
    if len(eligible) < 2:
        need(not m["gate"], "too few tracks")
        return
    win = True
    for o in eligible:
        rest = [r for r in valid if key(r)[0] != o]
        t = nested(rest, lambda r: float(r["k"])*float(r["disc"]))/nested(rest, lambda r: float(r["k"])**2)
        c = nested(rest, lambda r: float(r["disc"]))
        fold = m["folds"][str(o)]
        close(t, fold["trained"]["t_px"])
        close(c, fold["trained"]["constant_m"])
        for r in valid:
            if key(r)[0] == o:
                r.update(raw=float(r["disc"]), constant=float(r["disc"])-c, column=float(r["disc"])-t*float(r["k"]))
        for mode in ("raw", "constant", "column"):
            metrics([r for r in valid if key(r)[0] == o], lambda r: r[mode], fold[mode])
        win &= all(fold["column"][k] < fold["raw"][k] for k in ("mae", "rmse"))
    for mode in ("raw", "constant", "column"):
        metrics(valid, lambda r: r[mode], m["total"][mode])
    gain = m["total"]["constant"]["rmse"]-m["total"]["column"]["rmse"]
    close(gain, m["gain_over_constant_m"])
    need(m["gate"] == (len(eligible) >= 3 and win and gain >= .1), "transfer gate")


if __name__ == "__main__":
    check()
    print("PASS: exposure masks, restricted fits, nested weights, hold-one-fit-orbit-out and gate")
