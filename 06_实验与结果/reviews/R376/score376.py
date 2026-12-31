"""E075 只读密集核算与事后切分。只读封存结果，不执行匹配。"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lock376 import ARMS, CTRL, DIAG, EG, REC, REV, SHAPES, count, eq, load, need, read, seals, sha
from audit376 import SHAPE_PAIRS, arm, count_pairs, outcomes, sides, transitions

sys.path[:0] = [str(EG), str(REV/"R365")]
import archive75 as archive
from score365 import base_stat, check_close, pair, response, row, score333, scoring, taps

MAIN = archive.REGIONS


def provenance(run, doc, rows):
    gate, cross = count_pairs(run, doc)
    for key, scope, section, stat in cross:
        rows.append(row("movement", key, scope, stat, part=section))
    bank, mask = read(run, doc, "common_bank", "bank usable")
    usable = mask.any(2)
    trained = arm(run, doc, "trained", bank)
    for opposite in SHAPE_PAIRS:
        b = arm(run, doc, opposite, bank)
        for domain, keep in (("full", np.ones_like(usable)), ("usable", usable)):
            for state, m in sides(trained["on"], b["on"]).items():
                for label, k in outcomes(trained, b).items():
                    t = transitions(trained, b, keep & m & k)
                    rows.append(row("cross", opposite, domain, t, part=state+"_"+label))
    need(gate == archive.action(gate["n"], gate["swap"], gate["distinct"]), "action")
    seconds = doc["seconds"]
    for k in ("identity_inputs", "image", "absolute_and_stereo", "simple", "append_once",
              "spectrum", "render_original_0", "render_original_1"):
        rows.append(row("cost", k, "shared", dict(n=1, seconds=seconds[k])))
    for k in SHAPES:
        g = doc["geometry"][k]
        a = dict(n=g["total"], applied=g["applied"], changed=g["changed_relative_1e6"],
                 kept=g["total"]-g["applied"], binary=g["changed_binary"],
                 seconds=seconds["reload_lift_"+k], left_s=seconds["render_"+k+"_left"],
                 right_s=seconds["render_"+k+"_right"], valid=g["volume_valid"])
        for eye in ("left", "right"):
            eye_info = g[eye]
            a[eye+"_footprint"] = max(eye_info[t]["scaled_error"]["max"] for t in ("clipped", "pinhole"))
            a[eye+"_sigma_px"] = g["thickness"][eye]["all"]["sigma_delta_px"]["max"]
            a[eye+"_variance_px2"] = g["thickness"][eye]["all"]["variance_delta_px2"]["max"]
        rows.append(row("shape", k, "preparation", a))
    for name in ARMS:
        c = doc["counts"][name]
        a = dict(n=c["total"], seconds=seconds["match_"+name], samples=c["samples"],
                 queries=c["samples"]//49, slots=sum(c["slots"]), reset=c["zeroed"],
                 input_valid=c["input_valid"], active=c["active"], proposed=c["eligible"],
                 competes=c["competes"], updated=c["updated"], wins=sum(c["winners"]),
                 missing=c["missing"], filled=c["filled"], lost=c["lost"])
        for key in ("penalized", "entered", "left"):
            a[key] = c[key]["proposed"]
            a[key+"_winner"] = c[key]["winner"]
        rows.append(row("cost", name, "match", a))


def panel_for(scene, band):
    p = scoring.Panel(roi=scene.windows[band], q=scene.q, terrain=scene.tt,
                      ref_z_m=scene.z, ref_d_px=scene.d, old_d_px=scene.original,
                      fb_px_m=scene.fb, pooled_e073=band == "pooled", bound_m=None)
    for name, m in scene.domains(scene.windows[band]).items():
        eq(p.masks[name], m, name)
    eq(p.masks["fine"], scene.windows[band] & scene.tt & scene.fine, "fine")
    return p


def evaluate_band(p, band, maps, rows):
    scores = {name: p.score(d) for name, d in maps.items()}
    depths = {name: p.read(d)[1] for name, d in maps.items()}
    for scope, ix in taps(p).items():
        ref = response(p.z, ix)
        ys = {name: response(z, ix) for name, z in depths.items()}
        complete = np.isfinite(ys["original"])
        for name, y in ys.items():
            error = abs(y-ref)
            s = scoring.summary(error)
            native = base_stat(scores[name], scope)
            for key in ("n", "answered", "missing"):
                need(s[key] == native[key], "panel")
            check_close(s["capped_mm"], native["capped_mm"], "mean")
            if len(ix) == 1:
                for key in ("fine_hits", "near_gt1m", "far_gt1m", "le1px",
                            "recovered_to_1m", "newly_bad_or_missing"):
                    s[key] = native.get(key)
            if len(ix) == 3:
                s["ref_abs_mm"] = native.get("ref_abs_mm")
                s["pred_abs_answered_mm"] = native.get("pred_abs_answered_mm")
            rows.append(row("score", name, scope, s, band))
            if band == "pooled" and scope in MAIN:
                for part, cut in (("yes", complete), ("no", ~complete)):
                    sub = scoring.summary(error[cut])
                    if len(ix) == 1:
                        dp = maps[name].ravel()[ix[0]]-p.d.ravel()[ix[0]]
                        sub["fine_hits"] = count(cut & (error <= 1.) & (abs(dp) <= 1.))
                    rows.append(row("crop", name, scope, sub, part=part))
                rows.append(row("vs_crop", name, scope, pair(y, ys["original"], ref)))
        if band != "pooled":
            continue
        for first, second in archive.pair_names():
            if scope not in MAIN and not (first == "trained" and second in archive.METHODS):
                continue
            x, y = ys[first], ys[second]
            result = pair(x, y, ref)
            if len(ix) == 1:
                ok = np.isfinite(x) & np.isfinite(y)
                f, g = [(abs(ys[k]-ref) <= 1) & (abs(maps[k].ravel()[ix[0]]-p.d.ravel()[ix[0]]) <= 1)
                        for k in (first, second)]
                result.update(gained_fine=count(ok & f & ~g), lost_fine=count(ok & ~f & g))
            rows.append(row("pair", first, scope, result, part=second))
        if len(ix) == 3:
            rows.append(row("pair", "trained", scope,
                            pair(ys["trained"], np.zeros_like(ref), ref), part="flat"))
        del ys
    if band == "pooled":
        for name in archive.METHODS[1:]:
            full = p.detail(depths["trained"], depths[name])["pooled"]
            saved = next(r for r in rows if r["kind"] == "pair" and r["scope"] == "relief"
                         and r["method"] == "trained" and r["part"] == name)
            for k in ("gain_mm", "paired_gain_mm", "added_gain_mm", "lost_gain_mm"):
                check_close(saved.get(k), full[k], k)


def closure(rows):
    parent = REC/"E074"
    need(sha(parent/"trials.csv") == load(parent/"manifest.json")["outputs"]["trials.csv"],
         "E074 trials")
    old = archive.parse((parent/"trials.csv").read_bytes())
    ix = {(r["method"], r["band"], r["scope"]): r for r in old if r["kind"] == "score"}
    for name, previous in {**CTRL, "zer":"zer", "original":"original", "legacy":"legacy"}.items():
        diffs, n = [], 0
        for r in rows:
            if r["kind"] != "score" or r["method"] != name:
                continue
            prior = ix[previous, r["band"], r["scope"]]
            for k in ("n", "missing", "gt1_answered", "fail", "answered", "fine_hits",
                      "capped_mm", "conditional_mae_mm", "complete_mae_mm"):
                x, y = r.get(k), prior.get(k)
                if k.endswith("_mm"):
                    check_close(x, y, name+" "+k)
                    if x is not None:
                        diffs.append(abs(x-y))
                else:
                    need(x == y, name+" "+k)
                n += 1
        rows.append(row("closure", name, "all", dict(n=n, max_abs_mm=max(diffs),
                                                      delta_count=count(np.array(diffs) != 0))))


def cost(x, y, ref, flag, moved=None, swapped=None):
    """全域固定分母。贡献与条件均值不可互换。"""
    a, b, t = x[flag], y[flag], ref[flag]
    out = pair(a, b, t)
    da, db = abs(a-t), abs(b-t)
    gain = np.where(np.isfinite(b), np.minimum(db, 1.), 1.)-np.where(np.isfinite(a), np.minimum(da, 1.), 1.)
    n = len(ref)
    out.update(den=n, share_mm=float(gain.sum()*1000/n),
               magnitude_mm=float(abs(gain).sum()*1000/n),
               raw_share_mm=float((db-da).sum()*1000/n) if out["both"] == out["n"] else None)
    if moved is not None:
        out.update(changed=count(moved & flag), swap=count(swapped & flag))
    return out


def mechanisms(run, doc, p, rows):
    anchor = arm(run, doc, "trained")
    ix = taps(p)
    for name in SHAPE_PAIRS:
        other = arm(run, doc, name)
        x, y = (scoring.depth(a["d"], p.fb) for a in (anchor, other))
        moved = anchor["has"] & other["has"] & (anchor["d"] != other["d"])
        both = anchor["on"] & other["on"]
        different = anchor["on"] != other["on"]
        need(not np.any(moved & ~both & ~different), "both reset")
        wins = outcomes(anchor, other)
        states = sides(anchor["on"], other["on"])
        for k in MAIN:
            t = ix[k]
            a, b, target = (response(z, t) for z in (x, y, p.z))
            def any_at(mask):
                return np.logical_or.reduce([mask.ravel()[i] for i in t])
            if len(t) == 1:
                def add(kind, label, test):
                    out = cost(a, b, target, any_at(test), any_at(moved), any_at(wins["different"]))
                    rows.append(row(kind, name, k, out, part=label))
                for label, m in states.items():
                    add("by_reset", label, m)
                    for winner, w in wins.items():
                        add("joint", label+"_"+winner, m & w)
                for label, m in wins.items():
                    add("by_outcome", label, m)
            else:
                differs = any_at(different)
                active = any_at(both)
                off = any_at(~both)
                categories = dict(mismatch=differs, on=~off, mixed=~differs & active & off,
                                  off=~differs & ~active)
                for part, flag in categories.items():
                    rows.append(row("stratum", name, k, cost(a, b, target, flag, any_at(moved),
                                    any_at(wins["different"])), part=part))


def eligibility(run, doc, p, maps, rows):
    bank, mask = read(run, doc, "common_bank", "bank usable")
    for name in ARMS:
        allowed, estimate = read(run, doc, name+"_trace", "peak estimate")
        reason, win, fb = read(run, doc, name, "reason winner fallback")
        charged, entered, left, free = read(run, doc, name+"_votes", "penalized entered left competes")
        radius = 1.5 if name in archive.METHODS else 2.
        d = maps[name]
        for k in ("tt", "main", "fine", "outside"):
            m = p.masks[k]
            z, ref = p.z[m], p.d[m]
            c, u = bank[m], mask[m]
            def hit(q):
                return ((abs(q-ref[:, None]) <= 1.) &
                        (abs(scoring.depth(q, p.fb)-z[:, None]) <= 1.))
            capable = abs(c-ref[:, None]) <= radius
            base = hit(c)
            near = allowed[m] & hit(estimate[m])
            correct = hit(d[m, None])[:, 0]
            protected = np.isin(reason[m], [2, 3])
            won = win[m] >= 0
            branch = np.select([~np.isfinite(c).any(1), ~capable.any(1),
                                ~(capable & u).any(1), protected, ~near.any(1), ~won],
                               [0, 1, 2, 3, 4, 5], default=6)
            data = dict(n=len(z), radius_px=radius, near_raw=count(base.any(1)),
                        near_usable=count((base & u).any(1)), reachable=count(capable.any(1)),
                        reachable_usable=count((capable & u).any(1)),
                        near_vote=count(near.any(1)), near_competes=count((near & free[m]).any(1)),
                        near_charged=count((near & charged[m]).any(1)),
                        fine_hits=count(correct), fine_fallback=count(correct & ~won),
                        held=count(protected), missing=count(~np.isfinite(d[m])))
            for j, label in enumerate(("absent", "far", "support", "protected",
                                       "no_near_vote", "fallback", "lost_vote")):
                data["miss_"+label] = count(~correct & (branch == j))
            for j in (0, 1, 4):
                data["fallback_"+str(j)] = count(fb[m] == j)
            for key, flag in (("penalized", charged), ("entered", entered), ("left", left)):
                data[key] = count(m[..., None] & flag)
                data[key+"_winner"] = count(m[..., None] & flag & (win[..., None] == np.arange(5)))
            rows.append(row("eligibility", name, k, data))
        del allowed, estimate, charged, entered, left, free


def evaluate(run, prev, polar):
    lock, old = seals(run, prev, polar/"run/inputs/A_30.npz")
    certificate = load(HERE/"preflight.json")
    need(certificate["source"] == sha(run/"predictions.json") and
         certificate["hypothesis"] == lock["prediction_one"], "receipt")
    rows = []
    provenance(run, lock, rows)
    maps = {k: read(run, lock, k, "d")[0] for k in (*ARMS, "original", "zer")}
    for name, alias in CTRL.items():
        eq(maps[name], read(prev, old, alias, "d")[0], "control")
    # 仅在来源、预算和作用复核已提交后执行。只接三个旧包。
    scene = score333.load_scene(polar)
    maps["legacy"] = scene.original
    for band in ("480", "672", "pooled"):
        panel = panel_for(scene, band)
        evaluate_band(panel, band, maps, rows)
    closure(rows)
    mechanisms(run, lock, panel, rows)
    eligibility(run, lock, panel, maps, rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("previous", type=Path)
    ap.add_argument("polar", type=Path)
    ap.add_argument("--archive", action="store_true")
    args = ap.parse_args()
    rows = evaluate(args.run, args.previous, args.polar)
    if args.archive:
        archive.save(rows)
    else:
        csv = archive.table(rows)
        need(csv == (archive.HOME/"trials.csv").read_bytes(), "different table")
        need(archive.binary(archive.summarize(archive.parse(csv))) ==
             (archive.HOME/"summary.json").read_bytes(), "different summary")
    print("E075", len(rows), "rows")


if __name__ == "__main__":
    main()
