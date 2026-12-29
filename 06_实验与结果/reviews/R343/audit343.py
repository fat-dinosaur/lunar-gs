"""R343 post-hoc, aggregate-only accounting. No estimator calls and no point exports."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field343 import ARMS, HERE, MANIFEST, domain, g, identity, model, reader, replay, view
from cross.scalar import scalar

MAIN = ("sd", "thick", "combined", "los", "major_px", "origin_px", "own", "neighbor", "far",
        "away", "either", "both", "from_good", "stay", "enter", "leave", "never", "local_enter",
        "own_enter", "foreground", "background", "mean_abs_shift")
SHORT = ("sd", "thick", "combined", "far", "away", "either", "both", "from_good", "local_enter")


def n(a):
    return int(np.count_nonzero(a))


def stats(x, full=False):
    if not x.size:
        return None
    assert np.isfinite(x).all()
    mid, high = np.quantile(x, [.5, .9])
    row = dict(median=float(mid), p90=float(high))
    if full:
        row.update(mean=float(np.mean(x)), maximum=float(np.max(x)))
    return row


def fit(r, v, d):
    both = v["valid"] & (r["alpha"] > 0.)
    flips = (abs(r["z"]-d["truth"]) <= 1.) != v["good"]
    dz, da = abs(r["z"]-v["z"]), abs(r["alpha"]-v["alpha"])
    ok = both & (dz <= .001) & (da <= 1e-4) & ~flips
    return ok, dict(n=len(ok), record_valid=n(v["valid"]), cpu_valid=n(r["alpha"] > 0),
                    both=n(both), strict=n(ok), flip=n(flips & both),
                    above_mm=n(both & (dz > .001)), above_alpha=n(both & (da > 1e-4)),
                    abs_z_m=stats(dz[both], True), abs_alpha=stats(da, True),
                    abs_image=stats(abs(r["gray"]-v["image"]), True))


def cohort(sel, r, v, ok, full=False):
    hit = sel & v["valid"] & (r["alpha"] > 0.)
    a = dict(n=n(sel), valid=n(sel & v["valid"]), alpha_half=n(sel & v["valid"] & (v["alpha"] >= .5)),
             counted=n(hit), strict=n(ok & sel))
    for name in MAIN if full else SHORT:
        a[name] = stats(r[name][hit], full)
    return a


def trace(repaired, d, r, baseline, strict):
    mask = repaired & (r["alpha"] > 0)
    ref, s = d["truth"], d["source"]
    same = mask & r["root_here"]
    same_d = abs(g.FB/r["birth_z"]-g.FB/s) <= .001
    old_bad = abs(r["birth_z"]-ref) > 1.
    match = same & old_bad & same_d
    active = match & r["alive"]
    solo = active & (r["solo"] > 0.)
    seen = solo & (r["own_raw"] > 0.)
    # Re-composition is compared only where the CPU itself reconstructed a repair.
    good = mask & (abs(r["z"]-ref) <= 1.)
    drop = match & good
    without = (r["without_alpha"] > 0.) & (abs(r["without_z"]-ref) <= 1.)
    prior = mask & (baseline["alpha"] > 0)
    frozen = abs(r["frozen_z"]-ref) <= 1.
    shift = r["z"]-r["frozen_z"]
    assigned = r["frozen_z"]-baseline["z"]
    init_change = baseline["z"]-s
    assert np.allclose((init_change+assigned+shift)[prior], (r["z"]-s)[prior], atol=1e-10, rtol=0)
    assert (r["own_raw"] <= r["own_no_stop"]+1e-12).all()
    assert (r["own_no_stop"] <= r["solo"]+1e-12).all()
    assert n(match) == n(match & ~active)+n(active & ~solo)+n(solo & ~seen)+n(seen)
    return dict(
        counted=n(mask), cpu_good=n(good), strict=n(strict & mask),
        no_root=n(mask & ~same), exact_xy=n(same), same_d=n(same & same_d),
        same_xy_but_good=n(same & ~old_bad), exact_error=n(match),
        family_extinct=n(match & ~active), alive=n(active), no_footprint=n(active & ~solo),
        visible=n(seen), early_only=n(solo & ~seen), solo_n=n(solo),
        moved_farther=n(active & (r["family_z"] > r["birth_z"])),
        moved_nearer=n(active & (r["family_z"] < r["birth_z"])),
        solo_farther=n(solo & (r["own_z"] > r["birth_z"])),
        solo_good=n(solo & (abs(r["own_z"]-ref) <= 1.)),
        both_visible=n(seen & (baseline["own_raw"] > 0)),
        solo_weaker=n(active & (r["solo"] < baseline["solo"])),
        family_raw_declines=n(match & (r["own_raw"] < baseline["own_raw"])),
        attenuated_by_half=n(solo & (r["own_no_stop"] < r["solo"]*.5)),
        solo_weight=stats(r["solo"][solo]), loss_to_others=stats(r["external_block"][solo]),
        loss_to_cutoff=stats(r["stop_loss"][solo]), final_share_at_match=stats(r["own"][match]),
        start_share_at_match=stats(baseline["own"][match & prior]),
        own_enter_majority=n(mask & (r["own_enter"] > .5)),
        deletion_den=n(drop), repair_without=n(drop & without),
        broken_without=n(drop & ~without & (r["without_alpha"] > 0)), missing_without=n(drop & (r["without_alpha"] == 0)),
        initial_hits=n(prior), cpu_initial_good=n(prior & (abs(baseline["z"]-ref) <= 1.)),
        frozen_good=n(mask & frozen), cpu_both_good=n(good & frozen),
        majority_initially_good=n(mask & (r["from_good"] > .5)),
        majority_good_stayed=n(mask & (r["stay"] > .5)), majority_moved_in=n(mask & (r["enter"] > .5)),
        majority_local_enter=n(mask & (r["local_enter"] > .5)),
        majority_external=n(mask & (r["either"] > .5)), majority_far=n(mask & (r["far"] > .5)),
        majority_away=n(mask & (r["away"] > .5)), no_correct_center=n(mask & ((r["stay"]+r["enter"]) == 0)),
        cpu_mix_only=n(good & ((r["stay"]+r["enter"]) == 0)),
        init_abs_m=stats(abs(init_change[prior])), redistribution_abs_m=stats(abs(assigned[prior])),
        motion_abs_m=stats(abs(shift[mask])))


def probe(field, first, ids, d, r, take):
    rep = scalar(field, first["xyz"][ids], d["uv"][take], d["source"][take])
    has = np.isfinite(rep["z"]) & np.isfinite(r["z"][take])
    out = dict(n=len(take), shared=n(has))
    for key, x in rep.items():
        gap = abs(x[has]-r[key][take][has])
        out[key] = stats(gap, True)
    return out


def run(folder, polar, record):
    hashes = identity(folder, record)
    d = domain(polar)
    report = dict(seal=MANIFEST, fields_sha256=hashes, reference=reader.REFERENCE,
                  prior=reader.START, terrain=reader.LABELS, arms={})
    bands = d["windows"]
    coarse, fine = d["coarse"], d["fine"]
    end = {a: view(folder, a, "final", hashes, d) for a in ARMS}
    common = np.logical_and.reduce([coarse & v["good"] for v in end.values()])
    start = view(folder, ARMS[0], "init", hashes, d)
    report["domains"] = {k: dict(main=n(m), coarse=n(coarse & m), fine=n(fine & m),
                                common=n(common & m), init_good=n(m & coarse & start["good"]))
                         for k, m in bands.items()}
    rng = np.random.Generator(np.random.PCG64(343))
    for arm in ARMS:
        first, final, ids = model(folder, arm, hashes)
        if arm == ARMS[0]:
            initial = replay(first, first, np.arange(len(first["id"])), d)
            before, report["init_fit"] = fit(initial, start, d)
        r = replay(final, first, ids, d)
        v = end[arm]
        aligned, fit_row = fit(r, v, d)
        repaired = coarse & v["good"]
        row = report["arms"][arm] = dict(fit=fit_row, bands={}, scalar={})
        for k, m in bands.items():
            pick = m & repaired
            a = dict(answered=n(m & v["valid"]), coarse_answered=n(m & coarse & v["valid"]),
                     repair=cohort(pick, r, v, aligned, k == "pooled"),
                     fine=cohort(m & fine, r, v, aligned, k == "pooled"),
                     common=cohort(m & common, r, v, aligned),
                     init_good=n(pick & start["good"]))
            if k == "pooled":
                both = before & aligned
                new = pick & ~start["good"]
                a.update(strict_repair=cohort(pick & aligned, r, v, aligned),
                         strict_fine=cohort(m & fine & aligned, r, v, aligned),
                         half_repair=cohort(pick & (v["alpha"] >= .5), r, v, aligned),
                         new_repair=cohort(new, r, v, aligned),
                         trace=trace(pick, d, r, initial, both),
                         trace_strict=trace(pick & both, d, r, initial, both),
                         trace_new=trace(new, d, r, initial, both))
            row["bands"][k] = a
        for zone, mask in (("repair", repaired), ("fine", fine)):
            take = rng.choice(np.flatnonzero(mask), size=min(64, n(mask)), replace=False)
            row["scalar"][zone] = probe(final, first, ids, d, r, take)
        print(arm, "repair", n(repaired), "fine", n(fine), "aligned", n(aligned))
        del r
    assert identity(folder, record) == hashes
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--polar", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    data = run(opt.folder, opt.polar, HERE.parents[1]/"records/E062/predictions.json")
    raw = json.dumps(data, sort_keys=True, allow_nan=False, indent=2)
    with opt.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(raw+"\n")
