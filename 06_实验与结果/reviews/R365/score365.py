"""E074 独立评价。先验证现存封存件和无参考收据，再进入既有开发参考。"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify365 import (ALL, COMMON, PURE, REC, REV, ROOT, eq, load, need, package,
                       seals, sha, verify)

sys.path[:0] = [str(REV/"R359"), str(REV/"R333"), str(ROOT/"05_算法代码/ellipsoid_gs")]
import score359 as scoring
import score333
import archive74 as archive

EPS = scoring.EPS_MM
NAMES = (*ALL, "legacy")


def count(a):
    return int(np.count_nonzero(a))


def row(kind, method, scope, values, band="pooled", part="all"):
    # 空值在 CSV 中为空，只有显式给出的统计量才入表。
    payload = {k: int(v) if isinstance(v, (bool, np.bool_)) else v
               for k, v in values.items() if v is not None}
    return dict(kind=kind, method=method, band=band, scope=scope, part=part, **payload)


def check_close(x, y, label):
    need((x is None and y is None) or
         (x is not None and y is not None and abs(x-y) <= EPS), label)


def pair(field, control, target):
    """单位 m，正向为删项或其他对照减 field。逐个分母结算，未答各付 1 m。"""
    a, b = np.abs(field-target), np.abs(control-target)
    fa, fb = np.isfinite(a), np.isfinite(b)
    both, add, lost = fa & fb, fa & ~fb, ~fa & fb
    good_a, good_b = fa & (a <= 1), fb & (b <= 1)
    gain = np.where(fb, np.minimum(b, 1.), 1.)-np.where(fa, np.minimum(a, 1.), 1.)
    def portion(mask):
        return scoring.mean(np.where(mask, gain, 0.), 1000.)
    raw = b[both]-a[both]
    return dict(n=len(a), both=count(both), added=count(add), lost=count(lost),
                neither=count(~fa & ~fb), better=count(gain > 0), worse=count(gain < 0),
                tie=count(gain == 0), raw_better=count(raw > 0), raw_worse=count(raw < 0),
                raw_tie=count(raw == 0), new_gt1m=count(add & ~good_a),
                fixed_gt1m=count(both & good_a & ~good_b),
                introduced_gt1m=count(both & good_b & ~good_a),
                raw_shared_gain_mm=scoring.mean(raw, 1000.), gain_mm=scoring.mean(gain, 1000.),
                paired_gain_mm=portion(both), added_gain_mm=portion(add), lost_gain_mm=portion(lost))


def taps(panel):
    """只通过固定标签构建支持。横四边只检查两端，全地形起伏检查整个线段。"""
    where = {key: (np.flatnonzero(value),) for key, value in panel.masks.items()}
    for key in ("main", "fine", "tt", "outside"):
        m = panel.masks[key]
        y, x = np.nonzero(m[:, :-4] & m[:, 4:])
        l = y*m.shape[1]+x
        where["edge_"+key] = (l, l+4)
    ix = []
    for key, spec in scoring.STENCILS.items():
        item = scoring.indices(panel.masks["tt"], spec)
        where["h_"+key] = item
        ix.append(item)
    where["relief"] = tuple(np.concatenate(col) for col in zip(*ix))
    return where


def response(z, ix):
    a = z.reshape(-1)
    if len(ix) == 1:
        return a[ix[0]]
    if len(ix) == 2:
        return a[ix[1]]-a[ix[0]]
    return scoring.contrast(z, ix)


def base_stat(score, scope):
    if scope.startswith("edge_"):
        return score["x4"][scope[5:]]
    if scope == "relief" or scope.startswith("h_"):
        return score["detail_vs_flat"]["pooled" if scope == "relief" else scope[2:]]
    return score[scope]


def panels(scene, maps, band):
    p = scoring.Panel(roi=scene.windows[band], q=scene.q, terrain=scene.tt,
                      ref_z_m=scene.z, ref_d_px=scene.d, old_d_px=scene.original,
                      fb_px_m=scene.fb, pooled_e073=band == "pooled", bound_m=None)
    for key, mask in scene.domains(scene.windows[band]).items():
        eq(mask, p.masks[key], "region "+key)
    eq(scene.windows[band] & scene.tt & scene.fine, p.masks["fine"], "fine")
    primary = scoring.compare(p, {k: maps[k] for k in scoring.ARMS})
    scores = dict(primary["scores"])
    for name in NAMES:
        if name not in scores:
            scores[name] = p.score(maps[name])
    return p, scores, primary


def old_check(rows):
    """对齐 E073 表，按正覆盖 zer 与原整图 SGBM 的双精度指标核对。"""
    previous = REC/"E073"
    f = previous/"trials.csv"
    need(sha(f) == load(previous/"manifest.json")["outputs"]["trials.csv"], "E073 lock")
    with f.open(encoding="utf8", newline="") as handle:
        data = {(r["method"], r["support"], r["band"]): r for r in csv.DictReader(handle)}
    for name, key, mode in (("legacy", "SGBM", "original"), ("zer", "zer_final", "positive")):
        diffs = []
        n = 0
        for r in rows:
            if r["kind"] != "score" or r["method"] != name:
                continue
            scope = r["scope"]
            if scope not in ("main", "fine", "coarse", "outside", "q", "edge_main", "edge_fine"):
                continue
            prefix = {"edge_main": "x4", "edge_fine": "x4f"}.get(scope, scope)
            base = data[key, mode, "row"+r["band"]]
            for stat in ("n", "answered", "missing", "fail", "capped_mm", "conditional_mae_mm",
                         "complete_mae_mm", "conditional_p95_mm"):
                old = base[prefix+"_"+stat]
                a, b = r.get(stat), float(old) if old else None
                if stat.endswith("_mm"):
                    check_close(a, b, "closure "+name+"/"+prefix+"/"+stat)
                    if b is not None:
                        diffs.append(abs(a-b))
                else:
                    need(a == b, "count mismatch "+name+"/"+prefix+"/"+stat)
                n += 1
        rows.append(row("check", name, "closure",
                        dict(n=n, max_abs_mm=max(diffs), delta_count=sum(x != 0. for x in diffs))))


def assemble(panel, maps, scores, report, band, rows):
    grids = {k: panel.read(maps[k])[1] for k in NAMES}
    for scope, ix in taps(panel).items():
        ref = response(panel.z, ix)
        field = response(grids["field"], ix)
        crop = response(grids["original"], ix)
        crop_ok = np.isfinite(crop)
        for name in NAMES:
            estimate = response(grids[name], ix)
            delta = abs(estimate-ref)
            stat = scoring.summary(delta)
            base = base_stat(scores[name], scope)
            for key in ("n", "answered", "missing"):
                need(stat[key] == base[key], "component count "+scope)
            check_close(stat["capped_mm"], base["capped_mm"], "component cap")
            if len(ix) == 3:
                stat.update({k: base.get(k) for k in ("ref_abs_mm", "pred_abs_answered_mm",
                             "signed_scale", "residual_rms_mm", "ref_rms_mm", "untouched_tt")})
            else:
                stat.update(base)
            valid = delta[np.isfinite(delta)]
            stat["conditional_p95_mm"] = float(np.quantile(valid, .95)*1000.) if valid.size else None
            rows.append(row("score", name, scope, stat, band))
            if band != "pooled":
                continue
            if scope in ("main", "tt", "fine", "edge_fine", "relief"):
                for lab, use in (("crop_yes", crop_ok), ("crop_no", ~crop_ok)):
                    sub = scoring.summary(delta[use])
                    if len(ix) == 1:
                        dp = maps[name].ravel()[ix[0]][use]-panel.d.ravel()[ix[0]][use]
                        sub["fine_hits"] = count((abs(dp) <= 1) & (delta[use] <= 1))
                    rows.append(row("split", name, scope, sub, part=lab))
                rows.append(row("vs_crop", name, scope, pair(estimate, crop, ref)))
            if name != "field":
                p = pair(field, estimate, ref)
                if len(ix) == 1:
                    d0 = panel.d.ravel()[ix[0]]
                    good = [(abs(z-ref) <= 1) & (abs(maps[k].ravel()[ix[0]]-d0) <= 1)
                            for k, z in (("field", field), (name, estimate))]
                    shared = np.isfinite(field) & np.isfinite(estimate)
                    p.update(gained_fine=count(shared & good[0] & ~good[1]),
                             lost_fine=count(shared & good[1] & ~good[0]))
                if scope == "tt" and name in report["transitions_tt"]:
                    origin = report["transitions_tt"][name]
                    for k, j in (("added", "newly_answered"), ("lost", "lost"),
                                 ("new_gt1m", "new_gt1m"), ("raw_better", "closer"),
                                 ("raw_worse", "farther"), ("raw_tie", "equal"),
                                 ("gained_fine", "gained_fine"), ("lost_fine", "lost_fine"),
                                 ("fixed_gt1m", "fixed_gt1m"), ("introduced_gt1m", "introduced_gt1m")):
                        need(p[k] == origin[j], "point comparison "+j)
                rows.append(row("pair", name, scope, p))
        if band == "pooled" and len(ix) == 3:
            rows.append(row("pair", "flat", scope, pair(field, np.zeros_like(ref), ref)))
            for name, details in report["paired_detail"].items():
                key = "pooled" if scope == "relief" else scope[2:]
                x = next(v for v in reversed(rows) if v["kind"] == "pair" and v["method"] == name
                         and v["scope"] == scope)
                for k in ("gain_mm", "paired_gain_mm", "added_gain_mm", "lost_gain_mm"):
                    check_close(x.get(k), details[key][k], "paired comparison "+k)


def diagnosis(run, lock, panel, maps, rows):
    """所有切分都在交付的选择之后，不用参考重选。"""
    bank, usable = package(run, lock, "common_bank", "bank usable")
    fields = {k: package(run, lock, k, "winner fallback zeroed") for k in ("field", "ablation")}
    (wa, fa, za), (wb, fb, zb) = fields.values()
    def source(w, fallback):
        ix = np.where(w >= 0, w, fallback)
        c = np.take_along_axis(bank, ix.clip(0)[..., None], 2)[..., 0]
        return np.where(ix < 0, np.nan, c)
    ca, cb = source(wa, fa), source(wb, fb)
    x, y = maps["field"], maps["ablation"]
    shared = np.isfinite(x) & np.isfinite(y)
    changed = shared & (x != y)
    eq(np.isfinite(x), np.isfinite(y), "support drift")
    need(not np.any(changed & za & zb), "two zero slopes but unequal results")
    eq(np.isfinite(ca), np.isfinite(x), "field source")
    eq(np.isfinite(cb), np.isfinite(y), "ablation source")
    # 三种独立划分。winner=-1 表示走后备；槽号不同未必原始视差不同。
    classes = dict(
        slot_same=(wa >= 0) & (wa == wb),
        slot_switch=(wa >= 0) & (wb >= 0) & (wa != wb),
        slot_field_only=(wa >= 0) & (wb < 0),
        slot_ablation_only=(wb >= 0) & (wa < 0),
        slot_fallback=(wa < 0) & (wb < 0) & shared,
        slot_missing=~shared,
        reset_both=za & zb, reset_none=~za & ~zb,
        reset_field=za & ~zb, reset_ablation=~za & zb,
        origin_same=shared & (ca == cb), origin_switch=shared & (ca != cb), origin_missing=~shared)
    for prefix in ("slot_", "reset_", "origin_"):
        need((sum(v.astype(int) for k, v in classes.items() if k.startswith(prefix)) == 1).all(),
             "partition "+prefix)
    classes.update(any=np.ones_like(za), differs=changed,
                   large=changed & (np.abs(x-y) > 1), unchanged=shared & ~changed)
    for part, m in classes.items():
        rows.append(row("location", "ablation", "crop", dict(n=count(m),
                        changed=count(m & changed), slot_changed=count(m & (wa != wb)),
                        over1px=count(m & (np.abs(x-y) > 1)), over4px=count(m & (np.abs(x-y) > 4)),
                        effective_same=count(m & (ca == cb))), part=part))
    a, b = (scoring.depth(d, panel.fb) for d in (x, y))
    for k in ("tt", "main", "fine", "coarse", "middle", "outside"):
        for part, flag in classes.items():
            m = panel.masks[k] & flag
            cut = pair(a[m], b[m], panel.z[m])
            v = m & shared
            hg = (abs(a[v]-panel.z[v]) <= 1) & (abs(x[v]-panel.d[v]) <= 1)
            ho = (abs(b[v]-panel.z[v]) <= 1) & (abs(y[v]-panel.d[v]) <= 1)
            cut.update(changed=count(changed & m), over1px=count(m & (abs(x-y) > 1)),
                       gained_fine=count(hg & ~ho), lost_fine=count(ho & ~hg))
            rows.append(row("cut", "ablation", k, cut, part=part))
    # 各模板按涉及的三点分解。双侧、中心和模板都保持原址。
    for k, ix in taps(panel).items():
        if k not in ("edge_fine", "edge_main", "relief"):
            continue
        ref, f, g = (response(z, ix) for z in (panel.z, a, b))
        def touches(test):
            return np.logical_or.reduce([test.ravel()[i] for i in ix])
        switch = touches(shared & (ca != cb))
        value = touches(changed)
        reset = touches(za != zb)
        for label, subset in dict(origin_any=switch, origin_refine=~switch & value,
                                  origin_no_change=~switch & ~value,
                                  reset_different=reset, reset_equal=~reset).items():
            rows.append(row("support", "ablation", k, pair(f[subset], g[subset], ref[subset]),
                            part=label))


def rescue(run, lock, p, maps, rows):
    """枚举各自的原始候选、合法槽、已算细化与最终状态。没有用标签生成试探。"""
    for group, names in (("photo", PURE), ("common", COMMON)):
        bank, mask = package(run, lock, group+"_bank", "bank usable")
        for name in names:
            peak, trial = package(run, lock, name+"_trace", "peak estimate")
            reason, fallback, winner = package(run, lock, name, "reason fallback winner")
            d = maps[name]
            for scope in ("tt", "main", "fine", "outside"):
                m = p.masks[scope]
                ref, z = p.d[m], p.z[m]
                centers, supported = bank[m], mask[m]
                anchors = np.isfinite(maps["original"][m])
                estimate, ok = trial[m], peak[m]
                stage = reason[m]
                def close(c):
                    return ((np.abs(c-ref[:, None]) <= 1) &
                            (np.abs(scoring.depth(c, p.fb)-z[:, None]) <= 1))
                reach = abs(centers-ref[:, None]) <= 1.5
                tight = close(centers)
                qualify = close(estimate) & ok
                fine = close(d[m][:, None]).ravel()
                has = np.isfinite(d[m])
                won = winner[m] >= 0
                rough = np.abs(scoring.depth(d[m], p.fb)-z) > 1
                path = np.select([~np.isfinite(centers).any(1), ~reach.any(1),
                                  ~(supported & reach).any(1), (stage == 2) | (stage == 3),
                                  ~qualify.any(1), ~won], [0, 1, 2, 3, 4, 5], default=6)
                for label, sel in (("all", np.ones_like(won)), ("crop_yes", anchors),
                                   ("crop_no", ~anchors)):
                    get = lambda flag: count(flag & sel)
                    err = ~fine
                    data = dict(n=count(sel), raw_fine=get(tight.any(1)),
                                usable_fine=get((tight & supported).any(1)),
                                eligible_fine=get(qualify.any(1)), fine_hits=get(fine),
                                missing=get(~has), gt1_answered=get(rough),
                                fallback_fine=get(fine & ~won), strict_fine=get(fine & won))
                    for j, key in enumerate(("absent", "too_far", "unsupported", "anchor_blocked",
                                             "no_fine_peak", "no_gain", "other_peak")):
                        data["miss_"+key] = get(err & (path == j))
                    need(sum(v for k, v in data.items() if k.startswith("miss_"))
                         + data["fine_hits"] == data["n"], "funnel")
                    for j in (0, 1, 4):
                        data["fallback_"+str(j)] = get(fallback[m] == j)
                    rows.append(row("candidates", name, scope, data, part=label))
            del peak, trial


def evaluate(polar, run):
    photo = polar/"run/inputs/A_30.npz"
    need(verify(photo, run) == load(HERE/"preflight.json"), "failed before reference")
    lock = seals(photo, run)
    maps = {a: package(run, lock, a, "d")[0] for a in ALL}
    # 扫描只在所有预测验收之后载入。原解使用 R333 的整幅匹配指纹。
    scene = score333.load_scene(polar)
    maps["legacy"] = scene.original
    z, alpha = package(run, lock, "field_input/final_view", "z alpha")
    expected = scoring.depth(z.astype(np.float64), scene.fb)
    expected[~((alpha > 0) & (alpha <= 1))] = np.nan
    eq(maps["zer"], expected, "zer projection")
    rows = []
    for band in ("480", "672", "pooled"):
        panel, scores, verdict = panels(scene, maps, band)
        assemble(panel, maps, scores, verdict, band, rows)
    old_check(rows)
    diagnosis(run, lock, panel, maps, rows)
    rescue(run, lock, panel, maps, rows)
    return rows, verdict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("polar", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--archive", action="store_true", help="写正式记录，只允许创建新文件")
    args = p.parse_args()
    rows, verdict = evaluate(args.polar, args.run)
    if args.archive:
        archive.archive(rows, verdict)
    else:
        out = archive.table(rows)
        need(out == (archive.HOME/"trials.csv").read_bytes(), "trials mismatch")
        summary = archive.summary(archive.parse(out))
        need(archive.binary(summary) == (archive.HOME/"summary.json").read_bytes(), "summary mismatch")
    print("E074", len(rows), "rows", verdict["selection_screen"])


if __name__ == "__main__":
    main()
