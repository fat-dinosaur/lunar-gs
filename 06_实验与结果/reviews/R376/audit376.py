"""在接触参考之前完成全图读出、预算、资格和交叉计数。"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lock376 import ARMS, CTRL, DIAG, REV, SH, count, eq, need, read, seals, sha, load

SIDES = ("both", "first", "second", "neither")
OUTCOMES = ("same", "different", "first_only", "second_only", "fallback", "missing")
SHAPE_PAIRS = ("flip", "ordered", "thin", "median")


def arm(run, doc, key, bank=None):
    d, w, f, z, s = read(run, doc, key, "d winner fallback zeroed slopes")
    out = dict(d=d, w=w, f=f, on=~z, finite=np.isfinite(s).all(2),
               natural_zero=(s == 0).all(2), has=np.isfinite(d))
    if bank is not None:
        index = np.maximum(w, f)
        value = np.take_along_axis(bank, index.clip(0)[..., None], 2)[..., 0]
        out["center"] = np.where(index >= 0, value, np.nan)
        eq(out["has"], np.isfinite(out["center"]), "source")
    return out


def sides(a, b):
    return dict(zip(SIDES, (a & b, a & ~b, ~a & b, ~(a | b))))


def outcomes(a, b):
    p, q = a["w"] >= 0, b["w"] >= 0
    double = p & q
    return dict(zip(OUTCOMES, (double & (a["w"] == b["w"]), double & (a["w"] != b["w"]),
                p & ~q, q & ~p, ~p & ~q & (a["has"] | b["has"]),
                ~a["has"] & ~b["has"])))


def transitions(a, b, domain):
    # 固定计数在操作之前给定。先列出可答、赢家，再查中心，绝不从终值猜槽。
    i, j = a["w"], b["w"]
    winners = (i >= 0) & (j >= 0)
    changed = winners & (i != j)
    equal = a["center"] == b["center"]
    valid = a["has"] & b["has"]
    delta = abs(a["d"]-b["d"])
    parts = dict(both_answer=valid, both_win=winners, swap=changed,
                 distinct=changed & ~equal, coincident=changed & equal,
                 same_slot_move=winners & (i == j) & (delta > 0),
                 win_to_fallback=(i >= 0) & (b["f"] >= 0),
                 fallback_to_win=(j >= 0) & (a["f"] >= 0),
                 fallback_source_change=a["f"] != b["f"], support_lost=a["has"] & ~b["has"],
                 support_gained=~a["has"] & b["has"], both_missing=~(a["has"] | b["has"]),
                 moved=delta > 0, gt01=delta > .1, gt1=delta > 1,
                 winner_index_change=i != j, zeroing_change=a["on"] != b["on"])
    return dict(n=count(domain), **{k: count(domain & v) for k, v in parts.items()})


def verify_one(run, doc, name, bank, usable, backup, mask, image):
    # 沿用已审阅的 R372 逐槽检查器，不导入匹配器。独立再核资格、预算、标记及原答。
    import check_lock
    c = doc["counts"][name]
    policy = doc["config"]["arms"][name]["policy"]
    check_lock.arm(run, name, policy, c, bank, usable, backup, mask, image)
    d, w, reason, fallback, z, slope = read(run, doc, name, "d winner reason fallback zeroed slopes")
    finite = np.isfinite(slope).all(2)
    eq(~finite | (np.abs(slope).sum(2) > .75), z, "disabled")
    raw = bank[..., 0]
    start, done, updated = np.isfinite(raw), np.isfinite(d), w >= 0
    need(np.all((d[done] > 0)) and not np.isinf(d).any(), "output")
    need(not np.any(start & ~done), "lost initial")
    eq((fallback >= 0), done & ~updated, "fallback")
    eq(d[~updated], backup[~updated], "held")
    peak, mid, est = read(run, doc, name+"_trace", "peak mid estimate")
    attempts, competes, used = read(run, doc, name+"_votes", "samples competes updated")
    eq(np.isfinite(attempts), np.broadcast_to(usable[..., None], (*usable.shape, 4)), "all calls")
    need(not np.any(peak & ~usable) and not np.any(used & ~competes), "unavailable")
    hold = start & ~usable[..., 0]
    flat = start & (mid[..., 0] == -2)
    why = np.select([updated, hold, flat, ~usable.any(2), ~(mid >= -1).any(2),
                     ~peak.any(2)], [0, 2, 3, 1, 4, 5], default=6)
    eq(reason, why, "status")
    # 按逐槽 updated 的最后一次回写，反向恢复胜者。
    last = np.max(np.where(used, np.arange(5, dtype=np.int8), -1), axis=2)
    eq(last, w, "last update")
    y, x = np.nonzero(updated)
    ids = y, x, w[y, x]
    eq(d[updated], est[ids], "chosen estimate")
    need(np.all(usable[ids]) and np.all(peak[ids]), "winner support")
    cap = .5 if policy == "strict" else 1.
    # 初版的反减不总能还原存储前的浮点步长。仍记录失败位置，只接受精确端点。
    drift = usable & (abs(est-bank) > cap)
    need(not np.any(usable & ((est < bank-cap) | (est > bank+cap))), "endpoint bounds")
    need(np.all(est[drift] == bank[drift]+np.copysign(cap, est[drift]-bank[drift])),
         "non-endpoint movement")
    r, col, k = np.nonzero(drift)
    rounding = dict(subtraction_over=count(drift), qualified=count(drift & peak),
                    won=count(w[r, col] == k), positive=count(est[drift] > bank[drift]),
                    slot_hist=np.bincount(k, minlength=5).tolist(),
                    max_excess_px=float((abs(est[drift]-bank[drift])-cap).max(initial=0)))
    ct = dict(total=d.size, raw=count(start), answered=count(done), missing=count(~done),
              changed=count(start & (raw != d)), filled=count(done & ~start), lost=count(start & ~done),
              bad_slopes=count(~finite), wide_slopes=count(z & finite), zeroed=count(z),
              active=count(~z), input_valid=count(finite), slots=usable.sum((0, 1)).tolist(),
              samples=count(np.isfinite(attempts))*49, winners=[count(w == k) for k in range(5)],
              eligible=count(peak), competes=count(competes), updated=count(used),
              reasons={k: count(reason == i) for i, k in enumerate(doc["config"]["reasons"])},
              fallback={str(i): count(fallback == i) for i in (0, 1, 4)},
              tap_slots=count(usable[mask]), refined=count(d[updated] != bank[ids]))
    for k, v in ct.items():
        need(c[k] == v, "count "+name+" "+k)
    return dict(rounding=rounding, natural_zero=count((slope == 0).all(2)), slots=ct["slots"],
                queries=ct["samples"]//49, samples=ct["samples"], reset=count(z), filled=ct["filled"])


def slot_checks(run, prev, photo, doc, prior):
    sys.path[:0] = [str(REV/"R364"), str(REV/"R372")]
    import audit74
    img = audit74.images(photo)
    bank, valid, backup = read(run, doc, "common_bank", "bank usable backup")
    raw, = read(run, doc, "original", "d")
    zer, = read(run, doc, "zer", "d")
    audit74.validate_bank((bank, valid, backup), *img[2:], raw, zer)
    for t, source in CTRL.items():
        for ext, keys in (("", "d winner reason zeroed slopes fallback"),
                          ("_trace", "mid peak estimate score"), ("_samples", "y x slot xr right")):
            for a, b in zip(read(run, doc, t+ext, keys), read(prev, prior, source+ext, keys), strict=True):
                need(a.dtype == b.dtype, "control dtype")
                eq(a, b, "E074 "+source+ext)
    mask = np.zeros(SH, bool)
    mask.flat[np.random.Generator(np.random.PCG64(364)).choice(mask.size, 256, replace=False)] = True
    costs = {}
    for name in ARMS:
        costs[name] = verify_one(run, doc, name, bank, valid, backup, mask, img[:2])
    for name in DIAG:
        src = read(run, doc, name, "slopes zeroed")
        initial, = read(run, doc, name+"_votes", "samples")
        for mode, n in (("admit", 4), ("endpoints", 3)):
            other = name+"_"+mode
            for a, b in zip(src, read(run, doc, other, "slopes zeroed"), strict=True):
                eq(a, b, "control slopes")
            arr, = read(run, doc, other+"_votes", "samples")
            eq(initial[..., :n], arr[..., :n], "same first queries")
            del arr
        del initial
    return costs


def count_pairs(run, doc):
    bank, legal = read(run, doc, "common_bank", "bank usable")
    mask = legal.any(2)
    result = []
    init = None
    for key, locked in doc["contrasts"].items():
        ka, kb = key.split("__")
        a, b = (arm(run, doc, k, bank) for k in (ka, kb))
        for domain, m in (("full", np.ones_like(mask)), ("usable", mask)):
            calc = transitions(a, b, m)
            need(calc == locked[domain], key+" "+domain)
            result.append((key, domain, "all", calc))
        for label, field in (("active", "on"), ("finite", "finite")):
            for side, s in sides(a[field], b[field]).items():
                calc = transitions(a, b, s & mask)
                need(calc == locked[label][side], key+" "+label)
                if label == "active":
                    result.append((key, "usable", side, calc))
        if key == "trained__flip":
            # 不用已锁摘要算决定。重新从双赢地址建立含 -1 的交叉表。
            i, j = a["w"][mask].astype(int), b["w"][mask].astype(int)
            mat = np.bincount((i+1)*6+(j+1), minlength=36).reshape(6, 6)
            swap = int(mat[1:, 1:].sum()-mat[1:, 1:].trace())
            y, x = np.where(mask & (a["w"] >= 0) & (b["w"] >= 0) & (a["w"] != b["w"]))
            distinct = count(bank[y, x, a["w"][y, x]] != bank[y, x, b["w"][y, x]])
            init = dict(n=len(i), swap=swap, distinct=distinct, coincident=swap-distinct,
                        fraction=swap/len(i), pass_one=100*swap >= len(i))
            need(init == doc["prediction_one"] and swap == len(y), "action gate")
    need(init is not None, "missing comparison")
    return init, result


def audit(run, prev, photo):
    need(__debug__, "assertions required")
    doc, prior = seals(run, prev, photo)
    costs = slot_checks(run, prev, photo, doc, prior)
    gate, pairs = count_pairs(run, doc)
    return dict(source=sha(run/"predictions.json"), code=len(doc["config"]["code"]),
                files=len(doc["files"]), costs=costs, hypothesis=gate, contrast_rows=len(pairs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("previous", type=Path)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    proof = audit(args.run, args.previous, args.photo)
    dest = HERE/"preflight.json"
    if args.save:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(proof, f, indent=1, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        need(proof == load(dest), "different audit")
    print("verified", proof["hypothesis"])
