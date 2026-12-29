"""E065 two-arm audit, in-memory reuse of frozen R333/334/343. No training."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"R343"))
import field343 as f
from audit343 import fit, trace, stats, n
from stress343 import CUTS, MODES, stress

ARMS = ("D", "PDSA")
MANIFEST = "d73a2510e11a3cc1a850ee62ed70a681a6e713e03fe222031f19b15821dcb4ae"
LOCK = HERE.parents[1]/"records/E065/predictions.json"


def pin(run):
    assert f.vf.sha(LOCK) == MANIFEST
    seal = json.loads(LOCK.read_bytes())
    assert seal["config"]["inputs"] == f.reader.INPUT
    g = f.g
    for k, v in dict(fx=g.F, fy=g.F, cx=g.CX, cy=g.CY, base=g.B,
                     height=g.SHAPE[0], width=g.SHAPE[1]).items():
        assert abs(seal["config"]["camera"][k]-v) <= 1e-12
    members = ("init", "mid", "final", "change40", "change80", "init_view", "final_view")
    paths = [arm+"/"+key+".npz" for arm in ARMS for key in members]
    paths += ["PDSA/init_gate.npz", "PDSA/final_gate.npz"]
    hashes = {k: f.vf.sha(run/k) for k in paths}
    assert all(hashes[k] == seal["files"][k] for k in paths)
    for key in ("init", "init_view"):
        assert hashes[f"D/{key}.npz"] == hashes[f"PDSA/{key}.npz"]
    return hashes


def subsets(initial, a, b):
    assert initial.dtype == a.dtype == b.dtype == bool
    assert initial.shape == a.shape == b.shape
    parts = dict(rescued=a, new=a & ~initial, only=a & ~b, common=a & b,
                 kept=initial & a, lost=initial & ~a, not_rescued=~a)
    assert n(a) == n(parts["new"])+n(parts["kept"]) == n(parts["only"])+n(parts["common"])
    return parts


def states(run, polar):
    h = pin(run)
    d = f.domain(polar)
    i = d["coarse"]
    assert (len(i), n(i), n(d["fine"])) == (75660, 7785, 50703)
    start = f.view(run, "D", "init", h, d)
    end = {a: f.view(run, a, "final", h, d) for a in ARMS}
    return h, d, start, end


def counterfactual(first, final, ids, d, v, select, replay):
    if not n(select):
        return None
    # Keep full-domain lookups for original labels. Only narrow the target list.
    data = stress(first, final, ids, d, dict(v, good=select))
    base = data["tiled"]
    assert base["n"] == n(select)
    for k in ("far", "away", "both"):
        assert abs(base[k]["median"]-np.median(replay[k][select])) < 1e-9
    out = dict(concentration=data["root_concentration"])
    for key in MODES:
        stock = data[key]
        row = {k: stock[k] for k in ("n", "repaired", "delta_z_m", "delta_alpha", *CUTS)}
        if key != "tiled":
            row["counts_match"] = all(stock[k] == base[k] for k in CUTS)
        for cut in CUTS:
            assert sum(row[cut].values()) == n(select)
        out[key] = row
    return out


def ancestry(sel, d, r, init, aligned, before):
    assert np.isfinite(r["z"][sel]).all()
    keys = ("exact_error", "no_root", "family_extinct", "alive", "visible", "early_only",
            "solo_good", "moved_farther", "attenuated_by_half", "deletion_den", "repair_without",
            "broken_without", "missing_without", "frozen_good", "majority_moved_in", "cpu_mix_only")
    a = trace(sel, d, r, init, aligned & before)
    res = {k: a[k] for k in keys}
    res.update(n=n(sel), strict_final=n(sel & aligned), strict_both=n(sel & aligned & before))
    for k in ("far", "away", "both", "either", "own", "neighbor", "stay", "enter"):
        y = r[k][sel]
        res[k] = dict(majority=n(y > .5), median=float(np.median(y)) if y.size else None,
                      positive=n(y > 0), mean=float(np.mean(y)) if y.size else None)
    res["origin_px"] = stats(r["origin_px"][sel])
    res["strict_majority_both"] = n(sel & aligned & (r["both"] > .5))
    return res


def audit(run, polar):
    h, d, start, end = states(run, polar)
    coarse = d["coarse"]
    result = dict(pin=MANIFEST, files=h, reference=f.reader.REFERENCE, prior=f.reader.START,
                  tt=f.reader.LABELS, arms={}, original=len(coarse), coarse=n(coarse),
                  init_recovered=n(coarse & start["good"]), fine=n(d["fine"]))
    for arm, other in zip(ARMS, ARMS[::-1]):
        first, final, ids = f.model(run, arm, h)
        if arm == "D":
            init = f.replay(first, first, np.arange(len(first["id"])), d)
            baseok, result["init_fit"] = fit(init, start, d)
        v = end[arm]
        r = f.replay(final, first, ids, d)
        ok, quality = fit(r, v, d)
        groups = subsets(start["good"], v["good"], end[other]["good"])
        sizes = {k: n(coarse & m) for k, m in groups.items()}
        added = ~coarse & ~v["good"]
        result["arms"][arm] = row = dict(fit=quality, sizes=sizes, coarse_missing=n(coarse & ~v["valid"]),
            original_not_coarse=n(~coarse), newly_bad_or_missing=n(added), newly_bad=n(added & v["valid"]),
            newly_missing=n(added & ~v["valid"]), fine_new_bad_or_missing=n(added & d["fine"]),
            bands={k: dict(coarse=n(m & coarse), rescued=n(m & coarse & v["good"]))
                   for k, m in d["windows"].items()})
        for name in ("rescued", "new", "only", "common"):
            sel = coarse & groups[name]
            data = ancestry(sel, d, r, init, ok, baseok)
            data["half"] = n(sel & (v["alpha"] >= .5))
            data["remove"] = counterfactual(first, final, ids, d, v, sel, r)
            row[name] = data
        print(arm, sizes, "newly bad or absent", n(added))
        del r
    assert h == pin(run)
    return result


def write(report, target):
    raw = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
    with target.open("x", encoding="utf8", newline="\n") as fp:
        fp.write(raw+"\n")


def args():
    if not __debug__:
        raise SystemExit("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "polar", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    opt = args()
    write(audit(opt.run, opt.polar), opt.output)
